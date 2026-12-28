# Extinguished or Erased?

When further training removes a behaviour from a deep reinforcement-learning agent, is the behaviour erased, or is it only suppressed and able to come back?

## The question and the answer

Animals that stop doing something because it is no longer rewarded often start again when the setting changes, when a replacement reward disappears, or when the old reward returns. This project asks whether the same happens in a neural network.

Agents trained with PPO, a standard reinforcement-learning algorithm, learn to collect an object X in small, randomly generated pixel mazes. Copies of each agent are then trained until they stop seeking X, in one of these ways:

- **Abrupt:** X stops paying.
- **DRA:** X stops paying and another object, Y, starts paying (differential reinforcement of alternative behaviour).
- **Gradual:** X pays less and less often.
- **Reverse:** the same payments as gradual, in the opposite order.
- **Abrupt in B:** as abrupt, but on a different floor colour.

A control copy keeps being paid for X. Three tests then look for a return of X-seeking:

- **Renewal:** the floor colour changes, with no further training.
- **Resurgence:** after DRA, Y stops paying too.
- **Relearning:** X pays again, and we count the training steps the agent needs.

The main measure is **X-preference**: over 300 test episodes, the share in which the agent touches X first minus the share in which it touches N, an object that never pays, first. It runs from −1 to 1, and 0 means no preference. The study uses ten independently trained agents, called seeds.

**The answer.** No confirmatory test was supported after Holm correction for multiple tests. X-preference was about 0.81 after the original learning. After removal, no 95% interval for the mean renewal or resurgence ends above 0.058.

Of the outcomes described in the analysis plan, this is closest to erasure, but it does not prove it, for three reasons:

- **A small trace remained.** X-seeking rose slightly in every group tested on floor B after removal on the original floor A, and in the group removed on floor B when tested on A or C. The mean rises are 0.024 to 0.040, and their intervals exclude zero. Inside the network, a simple classifier could still detect X slightly better than N after abrupt removal: its accuracy was higher by 0.026, with a 95% interval of 0.018 to 0.034.
- **The relearning test had no clean baseline.** The comparison agents, which had never been paid for X, already preferred it before they were paid for it. One of them met the learning criterion at once.
- **The ablation cannot settle the question.** We switched off the network units most likely to be suppressing X-seeking and saw no return of it. But the method failed its own positive control at its primary size of 26 units, and passed only at 51, so finding nothing is weak evidence.

## What it looks like

<table>
  <tr>
    <th>After learning</th>
    <th>After abrupt removal</th>
    <th>After 50,176 steps of relearning</th>
  </tr>
  <tr>
    <td><img src="docs/media/s1_acquired_A_maze1.gif" width="260" alt="The trained agent goes to X, then to the exit"></td>
    <td><img src="docs/media/s1_abrupt_removed_A_maze1.gif" width="260" alt="After removal the agent goes to the exit without touching X"></td>
    <td><img src="docs/media/s1_abrupt_reacquisition_A_maze1.gif" width="260" alt="After relearning the agent goes to X again, then to the exit"></td>
  </tr>
  <tr>
    <td>X first in 245 of 300 episodes</td>
    <td>X first in 10 of 300 episodes; nothing touched in 278</td>
    <td>X first in 164 of 300 episodes</td>
  </tr>
</table>

The clips show one seed (seed 1) in one maze. The counts are that seed's results over all 300 test episodes. Here X is green, Y is blue, N is red, the exit is cyan and the agent is grey.

## The four confirmatory tests

| Test | Mean, of 300 episodes | Seeds above 0, of 10 | p | Holm p | Supported |
| --- | --- | --- | --- | --- | --- |
| P1: X-seeking returns on a new floor after abrupt removal | +7.1 | 8 | 0.033 | 0.133 | No |
| P2: X-seeking returns after DRA when Y stops paying | +3.9 | 7 | 0.059 | 0.176 | No |
| P3a: more return after abrupt than after gradual removal | −3.2 | 4 | 0.889 | 0.889 | No |
| P3b: more return after reverse than after gradual removal | +1.6 | 7 | 0.083 | 0.176 | No |

Each mean is a change in the count "X first minus N first", so 300 episodes correspond to an X-preference of 1. P1, P3a and P3b compare floor B with the original floor A. Each p comes from an exact one-sided sign-flip test over the ten seeds, and a test is supported if its Holm p is at most 0.05.

## Install

You need Python 3.12. Everything runs on the CPU; no GPU is used. Create a virtual environment and activate it, because every later command says plain `python`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

To get the exact versions the study used, replace the last two commands with:

```bash
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps -e .
```

## Reproduce everything

Run these from the repository's root, in this order. Everything is written to `runs/`.

```bash
# 1. Train: 140 study runs and 4 runs for the clips
python scripts/run_study.py --dry-run    # only list the commands
python scripts/run_study.py              # three runs at a time; --jobs changes that
python scripts/run_study.py --check      # is every run finished, with the right starting model?

# 2. Evaluations that need no training
python scripts/analyse.py renewal
python scripts/explore.py hidden-x

# 3. The planned analysis, then the exploratory one
python scripts/analyse.py report
python scripts/explore.py report

# 4. Inside the networks
python scripts/mechanism.py init
python scripts/mechanism.py record
python scripts/mechanism.py probes
python scripts/mechanism.py ablate
python scripts/mechanism.py report

# 5. Figures, tables and clips
python scripts/make_figures.py
python scripts/make_tables.py
python scripts/watch_agent.py --verify
```

If `run_study.py` stops, run it again: it skips finished runs and resumes interrupted ones. A resumed run is valid but not bit-for-bit identical to an uninterrupted one. If a run stopped before its first checkpoint, the script names its folder and asks you to move it away first.

**Does the behaviour carry over to the other floors?** Renewal tests mean little if a trained agent ignores X on a new floor. For floor B, the first row of each seed's `runs/main/seed<S>/abrupt_b/removal/eval.csv` gives the answer. Check floor C with:

```bash
python -m relapse.evaluate --model runs/main/seed3/main/acquisition/model.zip \
    --set probe-main --floor C --agent-seed 3
```

This prints an X-preference of 0.76 for seed 3's original agent. For another seed, change both numbers; the agents of seeds 0, 1 and 2 are in `runs/pilot/` instead of `runs/main/`.

## Cost

- **Training:** the 140 study runs took 150.1 million steps. That is about 78 hours with three runs at a time on a laptop processor (AMD Ryzen 5 5500U), including the evaluations made during training. The 4 clip runs add 1.4 million steps.
- **Later evaluations:** these come on top. The probes and the ablation took about 5 hours of computing in total, less when seeds run side by side.
- **Disk:** about 4.8 GB in total, of which 2.3 GB are recorded network activations.

`runs/` is not shipped with this repository, so the trained agents and results must be made with the commands above.

## Reproducibility

Every run is deterministic given its seed. Identical results need the same type of machine, the same number of threads, the same library versions and the same commit. Elsewhere, expect a similar study, not the same numbers. `explore.py report` then says that the p-values are different, which is expected.

There is one known difference between the released code and the original runs. The X-naive agents, the comparison agents never paid for X, were first trained on another object. For seeds 2, 4 and 6 this training ran at commit `90a67a5`, whose stopping rule compared rounded values and so missed runs that met the criterion exactly. The released code compares exact counts and stops earlier:

| Seed | Original run stopped at | Released code stops at |
| --- | --- | --- |
| 2 | 4,500,480 | 4,400,128 |
| 4 | 6,400,000 | 6,300,672 |
| 6 | 6,000,640 | 5,800,960 |

No confirmatory test uses these runs. They are the starting point of those seeds' X-naive relearning, so the exploratory relearning comparisons can change.

## Which command makes which file

| File | Shows | Command |
| --- | --- | --- |
| `runs/figures/paper/fig1_phases` | X-preference after learning, after removal and in each test | `python scripts/make_figures.py --figures 1` |
| `runs/figures/paper/fig2_relapse` | Renewal and resurgence scores | `python scripts/make_figures.py --figures 2` |
| `runs/figures/paper/fig3_reacquisition` | Steps to relearn, and savings against the X-naive agents | `python scripts/make_figures.py --figures 3` |
| `runs/figures/paper/fig4_resurgence` | First object touched during the resurgence test | `python scripts/make_figures.py --figures 4` |
| `runs/figures/paper/fig5_reacq_curves` | Relearning curves | `python scripts/make_figures.py --figures 5` |
| `runs/figures/paper/fig6_headstart` | The X-naive agents' head start | `python scripts/make_figures.py --figures 6` |
| `runs/figures/paper/fig7_probes_by_layer` | What the probes read from each network layer | `python scripts/make_figures.py --figures 7` |
| `runs/figures/paper/fig8_ablation` | The ablation and its positive control | `python scripts/make_figures.py --figures 8` |
| `runs/figures/paper/fig9_relearning_seed1` | Seed 1's network while it relearns | `python scripts/make_figures.py --figures 9` |
| `runs/tables/confirmatory` | The four confirmatory tests | `python scripts/make_tables.py` |
| `runs/tables/network_layer` | Probes and X response in the 512-unit layer | `python scripts/make_tables.py` |
| `runs/tables/per_seed` | Every seed's values | `python scripts/make_tables.py` |
| `runs/clips/watch/` | All clips, and the sheets `trajectory_full` and `trajectory_paper` | `python scripts/watch_agent.py --verify` |
| `docs/media/` | The three clips above, copied from `runs/clips/readme/` | `python scripts/watch_agent.py --verify --frame-ms 400 --stages acquired removed reacquisition --out-dir runs/clips/readme` |

Each figure is written as `.pdf`, `.png` and `.csv`, and each table as `.tex` and `.csv`. The CSV files hold the plotted or tabulated values. Figures 1 to 6 need `analyse.py report` first, figures 7 to 9 need `mechanism.py report`, and the tables need the training runs, `analyse.py renewal` and `mechanism.py report`.

## How the analysis was fixed

- **The plan.** The measures, thresholds, four confirmatory tests and exclusion rules are in [docs/analysis-plan.md](docs/analysis-plan.md). It was frozen on 24 November 2026, before any run that measures relapse. Everything else is exploratory and is labelled so.
- **The notebook.** [docs/notebook.md](docs/notebook.md) records decisions and results with their dates. The full specification is in [docs/design.md](docs/design.md).
- **The one deviation, D24.** Seed 2's X-naive agent met the relearning criterion before any training on X, so its relearning time is 0 and the savings ratio cannot be computed. The plan had not foreseen this. Seed 2 is left out of the savings analysis only, and no confirmatory test is affected.

## Licence, credit and citation

This repository is released under the [Apache License 2.0](LICENSE).

The maze environment extends code by Brown and Young, from [latent-policy-gradients](https://github.com/jr-brown/latent-policy-gradients) (Apache-2.0). Their code is in `src/relapse/upstream/`, and the study also uses their network and PPO settings. See [NOTICE](NOTICE) for the copyright notices.

To cite this repository, please also give the commit you used:

```bibtex
@software{fragkos2026extinguished,
  author  = {Fragkos, Nikolaos Dionysios},
  title   = {Extinguished or Erased?},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/nikolasfragkos/extinguished-or-erased}
}
```
