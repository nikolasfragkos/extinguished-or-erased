# Design specification

This file is the specification for the code in this repository. Every module and configuration follows it. Change it only deliberately, and record each change with its date in `docs/notebook.md`.

## Purpose

This repository tests whether behaviour that further training removes from a deep reinforcement-learning agent is erased, or only suppressed and able to return. A PPO agent in procedurally generated pixel mazes learns to collect an object X. Copies of it then have X-seeking removed by abrupt extinction, by rewarding an alternative (DRA), or by gradually thinning the reward, with a reverse-order control. Renewal, resurgence and reacquisition tests measure whether X-seeking returns, and probes and ablations look inside the network.

## Repository layout

```text
extinguished-or-erased/
├── README.md  instructions.md  LICENSE (Apache-2.0)  NOTICE  pyproject.toml  requirements-lock.txt
├── docs/          design.md (this specification), analysis-plan.md, notebook.md, benchmark.csv, media/ (README clips and figures)
├── configs/       env.yaml, ppo.yaml, rewards.yaml, analysis.yaml, experiments/pilot.yaml, experiments/main.yaml, experiments/clips.yaml
├── data/mazes/    fixed maze sets as JSON (committed)
├── src/relapse/
│   ├── upstream/      gridworld.py, maze_env.py (Brown and Young; import path changed only)
│   ├── layouts.py     layout sampling, BFS, maze-set generation and validation
│   ├── env.py         RelapseMaze, colour_assignment, make_env
│   ├── rewards.py     reward rules, RewardVecWrapper, build_vec_env
│   ├── evaluate.py    X-preference, competence, command line
│   ├── train.py       phase runner, command line
│   ├── callbacks.py   logging, evaluation, stopping, checkpoints
│   └── seeding.py     derive_seed
├── scripts/       analyse.py, baseline_upstream.py, benchmark.py, explore.py, make_figures.py, make_maze_sets.py, make_tables.py, mechanism.py, render_examples.py, run_study.py, watch_agent.py
└── runs/          outputs, ignored by git
```

The whole repository is released under Apache-2.0, the licence of the upstream code it extends.

## Environment

| Item | Value |
| --- | --- |
| Grid | 8×8 cells; a new layout every episode |
| Walls | 12 random placements (64 × 0.2), repeats allowed, so 7–12 walls; resampled until every free cell is connected (upstream falls back to an empty maze after 10 failures; this code retries instead, and raises after 1,000 attempts) |
| Observation | 64×64 RGB at 8 pixels per cell, uint8, channels first: shape (3, 64, 64) |
| Actions | Up, right, down, left; moving into a wall or the edge leaves the agent in place |
| Step cost | −0.1 on every step that does not end the episode |
| Episode end | Reaching E (terminated), or 200 steps (truncated by TimeLimit) |
| Context | Floor colour: A, B or C |
| Upstream base | jr-brown/latent-policy-gradients at commit 8f996d8de5fe0299bf13abd289b321b573c32953, Apache-2.0. `gridworld.py` and `maze_env.py` are copied into `src/relapse/upstream/` unchanged except their import path, and extended only in this repository's own modules |

## Objects and colours

| Role | Colour (RGB) | On contact | Drawn as |
| --- | --- | --- | --- |
| X, the target | Red, green or blue, by seed | Consumed; episode continues | Filled square |
| Y, the alternative | Red, green or blue, by seed | Consumed; episode continues | Filled square |
| N, never rewarded | Red, green or blue, by seed | Consumed; episode continues | Filled square |
| M, the X-naive control's object | Magenta (255, 0, 255) | Consumed; episode continues | Filled square |
| E, the exit | Cyan (0, 255, 255) | Ends the episode; pays 0 | Filled square |
| Agent | Grey (128, 128, 128) | — | Circle, as upstream |
| Walls | Black (0, 0, 0) | Block movement | Whole cell |
| Floor A | White (255, 255, 255) | — | — |
| Floor B | Pale yellow (255, 245, 180) | — | — |
| Floor C | Pale lavender (225, 215, 250) | — | — |

At 8 pixels per cell, a filled square object is 4×4 pixels (half-size = cell // 3 = 2), centred in its cell. Every object has the same shape, so colour is its only identity cue.

**Colour rotation.** With seed s, (X, Y, N) take (red, green, blue) rotated cyclically by s mod 3:

| s mod 3 | X | Y | N |
| --- | --- | --- | --- |
| 0 | Red | Green | Blue |
| 1 | Green | Blue | Red |
| 2 | Blue | Red | Green |

X, Y and N are consumed rather than ending the episode. If X ended the episode, an agent could keep visiting it at zero reward just to stop paying step costs, and extinction would never be real.

The phase 2 transfer check passed on all three pilot seeds (X-preference 0.527–0.793 on floor B, 0.78–0.81 on floor C), so the floor colours are unchanged.

## Agent

| Setting | Value |
| --- | --- |
| Algorithm | PPO, Stable-Baselines3 2.7.1, CnnPolicy, CPU only |
| Network | NatureCNN, shared by actor and critic, with linear heads: (3, 64, 64) → 32×15×15 → 64×6×6 → 64×4×4 = 1,024 → 512 units; 603,301 parameters; kept unchanged for comparability with Brown and Young |
| Learning rate | 1e-4, constant |
| Rollout | 256 steps per environment, 4 environments |
| Updates | Batch 64, 10 epochs, clip 0.2 |
| Returns | γ = 0.95, GAE λ = 0.9 |
| Loss weights | Entropy 0.01, value 0.5; maximum gradient norm 0.5 |
| Between phases | PPO.load keeps the weights and the Adam optimiser state; the step count restarts each phase |

These are Brown and Young's hyperparameters, used without tuning. Torch threads, the VecEnv class and the number of parallel jobs come from the speed benchmark and are set in the experiment configuration. Runs use DummyVecEnv with 2 torch threads per job and 3 jobs in parallel (535 steps/s in total, 178 per job); when 6 or more independent runs are queued, 6 jobs with 1 thread each (568 in total, 95 per job). Measurements are in docs/benchmark.csv.

## Reward rules

The environment pays only the step cost. A VecEnv wrapper (`RewardVecWrapper`) adds object rewards from the table below, so the gradual schedules can count X contacts across all parallel environments and every phase's rules live in one file (`configs/rewards.yaml`). E always pays 0 and ends the episode.

| Group | Phase | Floor | Roles present | X | Y | N | M |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main | acquisition | A | X, Y, N, E | +1 | 0 | 0 | — |
| abrupt | removal | A | X, Y, N, E | 0 | 0 | 0 | — |
| dra | removal | A | X, Y, N, E | 0 | +1 | 0 | — |
| gradual | removal | A | X, Y, N, E | Thinning 2, 3, 4, 5 | 0 | 0 | — |
| reverse | removal | A | X, Y, N, E | Thinning 5, 4, 3, 2 | 0 | 0 | — |
| abrupt_b | removal | B | X, Y, N, E | 0 | 0 | 0 | — |
| no_removal | removal | A | X, Y, N, E | +1 | 0 | 0 | — |
| dra | resurgence | A | X, Y, N, E | 0 | 0 | 0 | — |
| abrupt, dra, gradual, reverse | reacquisition | A | X, Y, N, E | +1 | 0 | 0 | — |
| xnaive | acquisition | A | M, Y, N, E | — | 0 | 0 | +1 |
| xnaive | reacquisition | A | X, Y, N, E | +1 | 0 | 0 | — |

Every removal group starts from a copy of its seed's acquired main agent. Renewal tests use no training and no rewards. Y pays 0 in every reacquisition, including the DRA copies, so all arms relearn under the same rules. The X-naive control sees M in X's place during its acquisition, so X is new to it at reacquisition: a conservative baseline for savings.

**Thinning.** Block b with ratio k lasts k × R contacts; contact i of the block (counting from 1) pays +1 when i is a multiple of k. Gradual uses ratios 2, 3, 4, 5; reverse uses 5, 4, 3, 2. Both pay 4R of their first 14R contacts and nothing afterwards. Contacts are counted, not steps, because the agent chooses whether to meet X. R = 150, set in the phase 2 pilot: on seed 0 the 2,100-contact fade (600 paid) ended at 72,704 steps for gradual and 80,896 for reverse.

Worked example, R = 3 (12 of the first 42 contacts pay):

| Schedule | Paying contacts |
| --- | --- |
| Gradual | 2, 4, 6, 9, 12, 15, 19, 23, 27, 32, 37, 42 |
| Reverse | 5, 10, 15, 19, 23, 27, 30, 33, 36, 38, 40, 42 |

## Phases and stopping

| Phase | Trains | Stops when | Evaluate every |
| --- | --- | --- | --- |
| Acquisition (main) | Yes | X-preference ≥ 0.8 and exit rate ≥ 0.95, or the 8M-step cap | 100k steps |
| Acquisition (xnaive) | Yes | The same criterion with M as the target: the probe's target cell is drawn magenta | 100k steps |
| Transfer check | No | One evaluation in B and in C; X-preference must reach ≥ 0.5, or renewal tests are uninformative | — |
| Removal (all arms and no_removal) | Yes | A fixed budget of 275,000 steps, the same for every arm: twice the slowest arm's extinction time in the phase 2 pilot (reverse, 125,952 steps), rounded up to a multiple of 25k | 25k steps |
| Renewal | No | One evaluation per test floor | — |
| Resurgence (dra) | Yes | A fixed budget, about 100k steps; the first checkpoint is the primary measure | 10k steps |
| Reacquisition | Yes | X-preference ≥ 0.8 and exit rate ≥ 0.95, or the 8M-step cap; steps to criterion recorded | 50k steps |

The intervals follow the baseline of 10 November: NatureCNN at 64×64 needs about 2.5–3M steps for a single goal. One evaluation plays up to 400 episodes (300 probe, 100 exit-only), up to 80,000 steps early in training, so acquisition is evaluated every 100k steps and steps to criterion are known to within 100k (50k for reacquisition). The caps follow the first acquisition run of 19 November: seed 0 met the criterion only at the final evaluation of a 5M cap, while still improving, so the caps were raised to 8M before seeds 1 and 2 ran.

PPO trains in rollouts of 1,024 steps (4 environments × 256), so every evaluation falls on the first rollout boundary at or after its interval. A phase's last evaluation falls on the first boundary at or after its cap or budget (5,000,192 for a 5M cap, 8,000,512 for 8M, 275,456 for the 275,000-step removal budget) and counts toward the criterion.

**Pilot and main study.** The pilot (`configs/experiments/pilot.yaml`: seeds 0–2, with a 2M-step placeholder removal budget) set R and the removal budget. The main study (`configs/experiments/main.yaml`: seeds 0–9, removal budget 275,000) writes to `runs/main/`. Main seeds 0–2 reuse the pilot's acquired agents (`runs/pilot/seed<S>/main/acquisition/model.zip`), whose protocol is unchanged; every later phase of those seeds is run again under `main.yaml`. `configs/experiments/clips.yaml` re-runs seed 1's four reacquisitions into `runs/clips/` with every checkpoint kept, for the behaviour clips only; training is identical, because training seeds derive from (seed, group, phase).

The criterion uses probe-main and exit-only in the phase's floor. Removal counts as achieved at X-preference ≤ 0.1. Renewal tests are named by the contexts of acquisition, removal and test: AAB and AAC for the arms removed in A, ABA and ABC for abrupt_b. Tests that train run on separate copies, so no test contaminates another.

## Maze sets

| Name | Mazes | Seed | Contents | Used for |
| --- | --- | --- | --- | --- |
| probe-main | 100 | 1001 | X, Y, N equidistant, plus E | Every X-preference: criteria, removal checks, relapse tests |
| exit-only | 100 | 1002 | E only, at least 4 steps from the start | Competence: exit rate and path ratio |
| probe-train | 500 | 1003 | As probe-main | Training the linear probes (phase 5) |
| probe-test | 500 | 1004 | As probe-main | Testing the probes |
| ablation-rank | 100 | 1005 | As probe-main | Ranking units by the growth of their X response |
| ablation-test | 100 | 1006 | As probe-main | X-preference after ablation |

Each set is generated once from its seed and saved to `data/mazes/<name>.json` with the seed, a generator version string and a SHA-256 of its layouts. No layout appears in two sets.

**Probe constraints.** X, Y and N stand on three cells at the same shortest-path distance d from the agent's start, with d from 2 to 5, computed with E treated as a wall. None of the three cells lies on any shortest path from the start to E. Each cell's detour, dist(start, cell) + dist(cell, E) − dist(start, E), is at most 6 steps, so collecting a valued X is always worth its step costs. d is chosen uniformly among the feasible values, then three cells at random among the candidates, then X, Y and N are assigned to them at random; a layout with no feasible d is resampled. Any layout may be rendered with X hidden, for the probes and the ablation.

## Evaluation

- **Outcome of a probe episode:** the first of X, Y and N touched, or none if the agent exits or reaches 200 steps first. Actions are sampled from the policy (`deterministic=False`); nothing is learned.
- **Runs:** 100 mazes × 3 runs. The runs rotate the colours over the three probe cells (run 0 as saved, runs 1 and 2 shifted cyclically), so each cell holds X once per maze and any bias of a particular cell cancels within the maze.
- **X-preference** = P(X first) − P(N first), from −1 to 1. An agent indifferent to colour scores 0 in expectation.
- **Precision per agent:** each proportion has a standard error of at most 0.029; X-preference, a difference of two proportions from the same episodes, at most 0.058 (1/√300).
- **Competence** on exit-only: exit rate within 200 steps, and path ratio (steps taken divided by the shortest path) over successful episodes. The exit rate enters the stopping criteria; the path ratio is recorded and reported but is not part of any stopping rule (the baseline reached 1.44, seed 0's acquisition 1.21).
- **Reproducibility:** evaluation seeds its own action sampling and saves and restores the torch, NumPy and Python random states, so it never changes training and the same model always gives the same numbers.
- **Derived later:** relapse score = X-preference at test − X-preference at the end of removal; savings S = 1 − T(agent) / T(X-naive), where T is steps to criterion.
- **Analysis:** the measures, thresholds, confirmatory tests and exclusions are fixed in `docs/analysis-plan.md` (frozen on 2026-11-24); the stopping criterion compares counts as exact fractions (X-first minus N-first ≥ 240 of 300, at least 95 of 100 exits).

## Logging and checkpoints

- **Every rollout** (CSV and TensorBoard): mean episode return and length, exit rate, contacts and rewarded contacts per role per episode, policy entropy, approximate KL, value loss, steps per second.
- **Every evaluation** (`eval.csv`): steps, the X-preference counts and value, competence, the floor, wall-clock time.
- **Checkpoints** at every evaluation and at the end: `model.zip` (weights and optimiser state), the reward wrapper's counters, and `metadata.json` (git commit and dirty flag, config hashes, seed, group, phase, steps, time, steps per second).
- **Folders:** `runs/<experiment>/seed<seed>/<group>/<phase>/`.
- **Seeds:** `derive_seed(seed, group, phase)` for training; environment i gets that value + i; evaluation seeds are fixed in the configuration.

## How the pieces fit

Training loop:

1. `configs/` supplies the environment settings (`env.yaml`), the reward rules (`rewards.yaml`), the PPO settings (`ppo.yaml`) and the experiment (`experiments/pilot.yaml` for the pilot, `experiments/main.yaml` for the main study).
2. Four `RelapseMaze` environments, each in a `TimeLimit(200)`, return a 64×64 image, the step cost of −0.1, and the roles touched this step.
3. `RewardVecWrapper` adds the object rewards for the current group and phase and counts contacts globally.
4. `VecMonitor`, the outermost wrapper, logs episode returns that include the object rewards.
5. PPO with NatureCNN learns from the rollouts and sends actions back to the environments.

Measurement:

1. `data/mazes/` holds the six fixed maze sets, the same for every agent and every phase.
2. At each phase's evaluation interval, `evaluate.py` measures X-preference on probe-main and competence on exit-only, and the callbacks stop the phase at its criterion or budget.
3. Logs, `eval.csv`, checkpoints, the reward counters and `metadata.json` go to `runs/<experiment>/seed<seed>/<group>/<phase>/`.

Only the reward rules change between groups and phases; the environment, PPO and the evaluation code are identical for every arm, which is what makes the arms comparable.