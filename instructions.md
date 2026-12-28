# Instructions

How to install the project, reproduce the study and find every output. The results are in [README.md](README.md).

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
| `docs/media/*.gif` | The six clips in the README, copied from `runs/clips/readme/` | `python scripts/watch_agent.py --verify --frame-ms 400 --stages acquired removed test resurgence reacquisition --out-dir runs/clips/readme` |
| `docs/media/fig*.png` | The seven figures in the README, copied unchanged from `runs/figures/paper/` | `python scripts/make_figures.py` |
| `docs/media/trajectory_paper.png` | The paths in the README, copied unchanged from `runs/clips/watch/` | `python scripts/watch_agent.py --verify` |

Each figure is written as `.pdf`, `.png` and `.csv`, and each table as `.tex` and `.csv`. The CSV files hold the plotted or tabulated values. Figures 1 to 6 need `analyse.py report` first, figures 7 to 9 need `mechanism.py report`, and the tables need the training runs, `analyse.py renewal` and `mechanism.py report`.

## How the analysis was fixed

- **The plan.** The measures, thresholds, four confirmatory tests and exclusion rules are in [docs/analysis-plan.md](docs/analysis-plan.md). It was frozen on 24 November 2026, before any run that measures relapse. Everything else is exploratory and is labelled so.
- **The notebook.** [docs/notebook.md](docs/notebook.md) records decisions and results with their dates. The full specification is in [docs/design.md](docs/design.md).
- **The one deviation, D24.** Seed 2's X-naive agent met the relearning criterion before any training on X, so its relearning time is 0 and the savings ratio cannot be computed. The plan had not foreseen this. Seed 2 is left out of the savings analysis only, and no confirmatory test is affected.
