# Analysis plan

Frozen on 2026-11-24, before any run that measures relapse (renewal, resurgence, reacquisition). Any later change is a deviation: it is recorded in `docs/notebook.md` with its date and reason, and reported in the paper.

## Unit, data and seeds

- The seed is the unit of analysis. Every arm starts from a copy of its seed's acquired agent, so arms are compared within seeds (paired).
- Seeds 0–9. Main seeds 0–2 reuse the pilot's acquired agents (`runs/pilot/seed<S>/main/acquisition/`) and seed 0's X-naive acquisition (`runs/pilot/seed0/xnaive/acquisition/`). Every other run uses `configs/experiments/main.yaml` and writes to `runs/main/`.
- Seeds are completed in order. The confirmatory tests use the first 10 seeds with complete data. If compute runs out, they use every complete seed, provided there are at least 7, and the cut is reported as a deviation. With 6 seeds the smallest possible p, 1/64 = 0.016, cannot pass the first Holm threshold, 0.05/4 = 0.0125.
- Every measure comes from `eval.csv`, `metadata.json` or `relapse.evaluate`, with evaluation seed 0. X-preference uses probe-main: 100 mazes × 3 colour rotations, 300 episodes. Exit rate uses exit-only: 100 mazes.

## Measures and thresholds

Thresholds are counts, and the code compares them as exact fractions, so no rounding decides a case.

| Measure | Definition |
| --- | --- |
| X-preference | (X-first − N-first) / 300 |
| Acquisition and reacquisition criterion | X-first − N-first ≥ 240, and at least 95 of 100 exits, at one evaluation |
| Removal achieved | X-first − N-first ≤ 30 at the last removal evaluation (275,456 steps), in the removal floor |
| End-of-removal value | X-preference at that last removal evaluation |
| Renewal score | X-preference of the final removal model in a test floor, minus its end-of-removal value |
| Resurgence score | X-preference at the first resurgence evaluation (10,240 steps), minus the end-of-removal value |
| Reacquisition time T | Steps to the reacquisition criterion, evaluated every 50k. A run that reaches the 8M cap gets T = 8,000,512 and is reported as censored |
| Savings | S = 1 − T(arm) / T(X-naive), within a seed |

Renewal is one evaluation per agent and test floor, with no training:

- arms removed in A (abrupt, dra, gradual, reverse): AAB on floor B and AAC on floor C;
- abrupt_b (removed in B): ABA on floor A and ABC on floor C;
- the no-removal agent: floors A, B and C, as the ceiling.

## Confirmatory predictions

| Prediction | Measure, per seed | Supported if |
| --- | --- | --- |
| P1: renewal after abrupt removal | AAB renewal score, abrupt | Mean > 0 |
| P2: resurgence after DRA | Resurgence score, dra | Mean > 0 |
| P3a: less relapse after gradual than abrupt | AAB renewal: abrupt minus gradual | Mean > 0 |
| P3b: less relapse after gradual than reverse | AAB renewal: reverse minus gradual | Mean > 0 |

- Each prediction uses an exact one-sided paired sign-flip test over seeds. p is the share of the 2^n sign patterns whose mean is at least the observed mean (1,024 patterns for 10 seeds). One-sided, because each prediction states a direction.
- The four tests form one family, Holm-corrected at α = 0.05. P3 holds only if both P3a and P3b are rejected.
- If P1 is not supported, P3a and P3b use savings instead of renewal: S(abrupt) − S(gradual) > 0 and S(reverse) − S(gradual) > 0. Without renewal after abrupt removal, there is no relapse for gradual removal to reduce. For this switch, P1 counts as supported if its own one-sided p is at most 0.05. The switch is decided before the Holm correction, because P1's Holm-adjusted p depends on P3's own tests.
- A floor change on its own lowers X-preference (seed 0 with no removal: 0.82 on A, 0.527 on B). That works against a positive renewal score, never for it, so the raw score is a conservative measure of renewal.

## Estimates

Every arm, test and measure is reported as the mean over seeds, with a 95% percentile bootstrap interval (10,000 resamples of seeds, generator seed 0). The interquartile mean (25% trimmed from each end) is the robustness check. Effects are given in X-preference units and as counts of the 300 episodes.

## Exclusions

- Acquisition: a seed that misses the criterion within 8M is replaced by the next seed (10, 11, …), and the replacement is reported.
- Removal: an arm whose X-first − N-first is above 30 at its last removal evaluation is left out of that seed's relapse tests for that arm, and reported.
- X-naive: an X-naive acquisition that reaches the 8M cap without the criterion is still that seed's savings baseline if it makes at least 95 of 100 exits at the cap. Otherwise its seed is left out of the savings analysis only. Seeds 0 and 3's X-naive acquisitions reached the cap with 98 and 97 exits.
- Crashes: a crashed run continues with `--resume` and is used, and resumed runs are reported, because a resume reseeds and is not bitwise identical to an uninterrupted run. A planned pause is handled by restarting the run from scratch, which repeats it exactly.
- No run is repeated, extended or dropped because of its result.

## Exploratory

Everything else is reported without confirmatory tests:

- AAC, ABA and ABC renewal, and DRA's renewal;
- renewal as a share of the no-removal ceiling: the renewal score divided by the same seed's no-removal X-preference on the same test floor;
- the full resurgence curve, ten evaluations to 100k;
- savings for every arm when P3 uses renewal;
- P(Y first), P(none first) and the reacquisition curves;
- path ratios and differences between colour rotations;
- the probes and ablations.

## Reading the outcome

| Outcome | Reading |
| --- | --- |
| No renewal, no resurgence and no savings over X-naive, with navigation intact | H1: removal erased X-seeking |
| P1 and P2 hold, P3 does not | H2: suppression that does not depend on the procedure |
| P1, P2 and P3 hold | H3: gradual removal changes the original learning |
| Gradual and reverse equally below abrupt (exploratory) | The amount of reward during removal matters, not its order: not H3 |
| Relapse in some tests only | Partial suppression; report which routes exist |

## Analysis code

`scripts/analyse.py` implements exactly this plan. Its tables are the ones the paper reports.
