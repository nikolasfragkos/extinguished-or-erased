"""Object rewards: payout rules, the reward configuration and the reward VecEnv wrapper.

The environment pays only the step cost. ``RewardVecWrapper`` adds each touched role's
payout, counting contacts per role across all parallel environments and all episodes
of a phase, which is what the thinning schedules count.
"""

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import gymnasium as gym
import numpy as np
import yaml
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper, VecMonitor
from stable_baselines3.common.vec_env.base_vec_env import VecEnvStepReturn

from relapse.env import EXIT_ROLE, make_env
from relapse.layouts import ROLES

RULE_NAMES = ("constant", "thinning")
PHASE_KEYS = ("floor", "roles", "rules")
COUNTER_KEYS = ("contacts", "rewarded")


class Rule(Protocol):
    """A payout rule: what the n-th contact with a role in this phase pays."""

    def payout(self, n: int) -> float: ...


@dataclass(frozen=True)
class Constant:
    """Pays ``value`` on every contact."""

    value: float

    def payout(self, n: int) -> float:
        _check_contact(n)
        return self.value


@dataclass(frozen=True)
class Thinning:
    """Pays ``value`` on every k-th contact of a block, then nothing.

    Block b with ratio k = ratios[b] lasts k * R contacts; contact i of the block,
    counted from 1, pays ``value`` when i % k == 0. After the last block every contact
    pays 0, so the schedule pays len(ratios) * R contacts of the first sum(ratios) * R.
    """

    ratios: tuple[int, ...]
    R: int
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "ratios", tuple(int(k) for k in self.ratios))
        if not self.ratios or min(self.ratios) <= 0:
            raise ValueError(f"Ratios must be positive integers: {self.ratios}")
        if int(self.R) != self.R or self.R <= 0:
            raise ValueError(f"R must be a positive integer, not {self.R}")

    def payout(self, n: int) -> float:
        _check_contact(n)
        start = 0  # contacts before the current block
        for k in self.ratios:
            length = k * self.R
            if n <= start + length:
                i = n - start
                return self.value if i % k == 0 else 0.0
            start += length
        return 0.0


def _check_contact(n: int) -> None:
    if n < 1:
        raise ValueError(f"Contacts are counted from 1, not {n}")


@dataclass(frozen=True)
class PhaseSpec:
    """The floor, the roles present and the payout rule per role for one phase."""

    floor: str
    roles: tuple[str, ...]
    rules: Mapping[str, Rule]


def load_reward_config(
    path: str | Path = "configs/rewards.yaml", *, R: int | None = None
) -> dict[str, Any]:
    """Read the reward configuration, override R if given and check every phase."""
    with Path(path).open() as f:
        reward_cfg = yaml.safe_load(f)
    for key in ("params", "groups"):
        if key not in reward_cfg:
            raise ValueError(f"{path} is missing key {key!r}")
    if R is not None:
        reward_cfg["params"]["R"] = R
    for group, phases in reward_cfg["groups"].items():
        for phase in phases:
            phase_spec(reward_cfg, group, phase)
    return reward_cfg


def make_rule(rule_cfg: Mapping[str, Any], R: int) -> Rule:
    """Build a rule from its configuration entry; thinning takes R from the params."""
    name = rule_cfg.get("rule")
    if name == "constant":
        return Constant(value=float(rule_cfg["value"]))
    if name == "thinning":
        return Thinning(
            ratios=tuple(rule_cfg["ratios"]), R=R, value=float(rule_cfg["value"])
        )
    raise ValueError(f"Unknown rule {name!r}; expected one of {RULE_NAMES}")


def phase_spec(reward_cfg: Mapping[str, Any], group: str, phase: str) -> PhaseSpec:
    """Return the resolved settings of one group and phase.

    Raises ValueError for an unknown group or phase, unknown or repeated roles, a
    missing exit, a rule for E or for an absent role, or a malformed rule.
    """
    groups = reward_cfg["groups"]
    if group not in groups:
        raise ValueError(f"Unknown group {group!r}; expected one of {list(groups)}")
    if phase not in groups[group]:
        raise ValueError(
            f"Group {group!r} has no phase {phase!r}; it has {list(groups[group])}"
        )
    entry = groups[group][phase]
    missing = [key for key in PHASE_KEYS if key not in entry]
    if missing:
        raise ValueError(f"{group}/{phase} is missing keys {missing}")

    roles = tuple(entry["roles"])
    unknown = sorted(set(roles) - set(ROLES))
    if unknown or len(set(roles)) != len(roles):
        raise ValueError(f"{group}/{phase}: roles must be distinct names from {ROLES}")
    if EXIT_ROLE not in roles:
        raise ValueError(f"{group}/{phase}: the exit {EXIT_ROLE} must be present")

    rule_cfgs = entry["rules"] or {}
    if EXIT_ROLE in rule_cfgs:
        raise ValueError(f"{group}/{phase}: the exit {EXIT_ROLE} takes no rule")
    absent = sorted(set(rule_cfgs) - set(roles))
    if absent:
        raise ValueError(f"{group}/{phase}: rules for absent roles {absent}")
    R = int(reward_cfg["params"]["R"])
    rules = {role: make_rule(rule_cfg, R) for role, rule_cfg in rule_cfgs.items()}
    return PhaseSpec(
        floor=str(entry["floor"]), roles=roles, rules=MappingProxyType(rules)
    )


def _zero_counts(roles: Sequence[str]) -> dict[str, dict[str, int]]:
    return {key: {role: 0 for role in roles} for key in COUNTER_KEYS}


class RewardVecWrapper(VecEnvWrapper):
    """Adds object rewards to a VecEnv of RelapseMaze environments.

    After each step it goes through the environments in index order and, within each,
    through ``info["touched"]`` in order. Every touch is the next contact with that role
    in this phase, shared by all environments, and pays the role's rule for that
    contact number; a role without a rule pays 0. The step's total object reward is
    added to the environment's reward and stored in ``info["object_reward"]``.

    Counters per role, of contacts and of rewarded (non-zero) contacts: ``cumulative``
    over the phase, which the rules read, and ``recent`` since the last ``pop_recent``.
    """

    def __init__(
        self, venv: VecEnv, roles: Sequence[str], rules: Mapping[str, Rule]
    ) -> None:
        super().__init__(venv)
        self.roles: tuple[str, ...] = tuple(roles)
        absent = sorted(set(rules) - set(self.roles))
        if absent:
            raise ValueError(f"Rules for roles not present: {absent}")
        self.rules: dict[str, Rule] = dict(rules)
        self.cumulative = _zero_counts(self.roles)
        self.recent = _zero_counts(self.roles)

    def reset(self) -> np.ndarray:
        return self.venv.reset()

    def step_wait(self) -> VecEnvStepReturn:
        obs, rewards, dones, infos = self.venv.step_wait()
        rewards = np.array(rewards, dtype=np.float32)
        for i, info in enumerate(infos):
            total = 0.0
            for role in info["touched"]:
                total += self._contact(role)
            rewards[i] += total
            info["object_reward"] = total
        return obs, rewards, dones, infos

    def _contact(self, role: str) -> float:
        """Count one contact with ``role`` and return what it pays."""
        if role not in self.roles:
            raise ValueError(f"Touched role {role!r} is not in this phase {self.roles}")
        self.cumulative["contacts"][role] += 1
        self.recent["contacts"][role] += 1
        rule = self.rules.get(role)
        payout = rule.payout(self.cumulative["contacts"][role]) if rule else 0.0
        if payout != 0.0:
            self.cumulative["rewarded"][role] += 1
            self.recent["rewarded"][role] += 1
        return payout

    def pop_recent(self) -> dict[str, dict[str, int]]:
        """Return the counts since the last call and start a new window."""
        recent = self.recent
        self.recent = _zero_counts(self.roles)
        return recent

    def state_dict(self) -> dict[str, Any]:
        """The counters, so a resumed phase continues its schedules exactly."""
        return {
            "roles": list(self.roles),
            "cumulative": copy.deepcopy(self.cumulative),
            "recent": copy.deepcopy(self.recent),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore counters saved by ``state_dict`` for the same roles."""
        if tuple(state["roles"]) != self.roles:
            raise ValueError(
                f"Saved roles {state['roles']} differ from this phase's {self.roles}"
            )
        for key in ("cumulative", "recent"):
            if set(state[key]) != set(COUNTER_KEYS) or any(
                set(state[key][name]) != set(self.roles) for name in COUNTER_KEYS
            ):
                raise ValueError(f"Saved {key} counters do not match {self.roles}")
        self.cumulative = copy.deepcopy(dict(state["cumulative"]))
        self.recent = copy.deepcopy(dict(state["recent"]))


def build_vec_env(
    env_cfg: Mapping[str, Any],
    reward_cfg: Mapping[str, Any],
    group: str,
    phase: str,
    seed: int,
    n_envs: int,
    vec_cls: Callable[[list[Callable[[], gym.Env]]], VecEnv],
    colours: Mapping[str, str],
) -> VecMonitor:
    """VecMonitor(RewardVecWrapper(vec_cls(...))) for one group and phase.

    Environment i is seeded with seed + i. ``colours`` comes from the agent's seed
    (``colour_assignment``), so it stays the same in every phase. The reward wrapper,
    with its counters, is the returned VecMonitor's ``venv``.
    """
    spec = phase_spec(reward_cfg, group, phase)
    factories = [
        make_env(env_cfg, spec.floor, spec.roles, colours, seed + i)
        for i in range(n_envs)
    ]
    reward_env = RewardVecWrapper(vec_cls(factories), spec.roles, spec.rules)
    return VecMonitor(reward_env)
