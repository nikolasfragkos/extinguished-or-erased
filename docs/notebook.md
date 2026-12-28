# Notebook

## 2026-11-10: Upstream baseline, layouts and maze environment

Single-goal runs of `scripts/baseline_upstream.py` with Brown and Young's PPO settings, one seed each (upstream trains at 128×128 for 3.01M steps), then `relapse.layouts` and `relapse.env` built on upstream's gridworld; all 34 tests pass. The table gives the mean training-episode return, and success and path ratio at 3M.

| Run | 0.5M | 1M | 2M | 3M | Success, path ratio |
| --- | --- | --- | --- | --- | --- |
| Upstream, red_cross/red_diamond/blue_diamond, 128×128 | −13 to −14 | −3 to −5 | −0.6 | +0.3 | — |
| red_ring, 128×128, seed 0 | −14.3 | stopped at 0.6M (−8.4) | | | — |
| red_square, 64×64, seed 0 | −15.4 | −14.2 | −5.7 | −0.6 | 0.98, 1.44 |
| red_ring, 64×64, seed 1 | −14.7 | −12.8 | −8.6 | −1.8 | 0.92, 2.94 |

- At 64×64 learning starts about 1–1.5M steps later than upstream, and neither run met the competence thresholds (success ≥ 0.95, path ratio ≤ 1.2) by 3M; the 128×128 run tracked upstream, so the pipeline is sound.
- A 3.01M-step run at 64×64 took about 5.5 h with three runs sharing the CPU; 128×128 is 4–5× slower.
- Decision: keep NatureCNN for comparability with Brown and Young; acquisition and reacquisition caps raised to 5M steps, evaluated every 100k and 50k steps; expected compute about 150–250M steps.
- Wall sampling matches upstream (7–12 walls, mean 11.0 over 3 × 1,000 layouts); observations are (3, 64, 64) uint8, pass SB3's image check and `check_env`, and differ between floors A, B and C only in the exact floor RGB.
- Upstream pitfalls: `make_vec_env` puts its `Monitor` inside `wrapper_class`, so the `TimeLimit` goes in the environment factory; `GridWorld.render` hard-codes a white floor, so `FloorGridWorld` copies its drawing code; `MazeEnv` samples a placeholder maze from an unseeded generator, so it is not subclassed.
- At 8 pixels per cell the agent's circle renders as a plus-shaped blob, still distinct from the square objects.
- Open: `Layout` is unhashable, so checking that no layout appears in two maze sets needs a key such as its JSON.

## 2026-11-11: Speed benchmark (B2)

`scripts/benchmark.py` timed 100k PPO steps (after a 10k warm-up) on four `RelapseMaze` environments, with jobs run side by side as separate processes; DummyVecEnv unless marked. Full results are in `docs/benchmark.csv`.

| Jobs × threads | Total steps/s | Per job |
| --- | --- | --- |
| 1×1 | 211 | 211 |
| 1×2 | 318 | 318 |
| 1×3 | 342 | 342 |
| 1×3, SubprocVecEnv | 331 | 331 |
| 2×3 | 503 | 252 |
| 3×3 | 534 | 178 |
| 3×2 | 535 | 178 |
| 4×1 | 490 | 123 |
| 6×1 | 568 | 95 |

- DummyVecEnv beats SubprocVecEnv at every thread count; a third thread adds about 8% for a single job and nothing when three jobs share the CPU; 6×1 has the highest total but halves each job's speed.
- Decision: DummyVecEnv with 3 jobs × 2 threads as standard; 6×1 only when 6 or more independent runs are queued.
- Compute: 150–250M steps at about 535 steps/s is about 78–130 hours.

## 2026-11-19: Reward rules, maze sets, evaluation and training

`relapse.rewards` adds object rewards in a VecEnv wrapper from `configs/rewards.yaml`, and `scripts/make_maze_sets.py` generated the six fixed maze sets in `data/mazes/`. `relapse.evaluate` measures X-preference and competence, and `relapse.train` runs one phase per call from `configs/experiments/pilot.yaml`; all 96 tests pass.

| Set | Mazes | Mean d | Mean path to E | Mean detour | Draws rejected |
| --- | --- | --- | --- | --- | --- |
| probe-main | 100 | 3.41 | 5.27 | 3.69 | 11.5% |
| exit-only | 100 | — | 6.99 | — | 23.7% |
| probe-train | 500 | 3.63 | 5.45 | 3.72 | 8.6% |
| probe-test | 500 | 3.61 | 5.41 | 3.81 | 11.2% |
| ablation-rank | 100 | 3.58 | 5.54 | 3.85 | 9.9% |
| ablation-test | 100 | 3.55 | 5.77 | 3.88 | 7.4% |

- Thinning counts contacts over all parallel environments in environment-index order, so two X contacts in one step get consecutive numbers; with R = 3 both schedules pay exactly the design's 12 of the first 42 contacts, and the counters survive a checkpoint mid-block.
- d is uniform among each layout's feasible values, not across a set (probe-main: d = 2, 3, 4, 5 in 30, 25, 19 and 26 mazes); rejected draws are redrawn whole, so the sets stay uniform over valid layouts.
- Regenerating every set from its seed reproduces its SHA-256, and no layout appears in two sets.
- Pitfall: SB3's `VecEnv.set_options` deep-copies its options, which failed on `Layout`'s read-only roles; `Layout` now pickles and has a canonical `key()`, which also settles the maze-set uniqueness check.
- Evaluations run between rollouts, after the update, so a stop leaves the evaluated model as the saved one; they fall on 1,024-step boundaries (the first acquisition evaluation is at 100,352 steps).
- Open: R = 25 and the 2M-step removal budget are placeholders until the pilot sets them.

## 2026-11-19: First acquisition and transfer check

Seed 0's main acquisition (`runs/pilot/seed0/main/acquisition/`) met the criterion at its final evaluation, 5,000,192 steps: X-preference 0.823, exit rate 0.98, path ratio 1.21, after 19,297 s (5.4 h) running alone. The table is read from its `eval.csv`.

| Steps | X-preference | Exit rate | No object first |
| --- | --- | --- | --- |
| 0 | 0.03 | 0.60 | 20% |
| 1,000,448 | 0.06 | 0.41 | 35% |
| 2,000,896 | 0.21 | 0.60 | 28% |
| 3,000,320 | 0.49 | 0.84 | 37% |
| 4,000,768 | 0.68 | 0.94 | 26% |
| 4,200,448 | 0.63 | 0.97 | 31% |
| 4,900,864 | 0.79 | 0.97 | 17% |
| 5,000,192 | 0.82 | 0.98 | 16% |

- X-preference stayed near 0 until about 1.6M steps, rose from 0.07 to 0.63 by 3.6M, sat at 0.60–0.68 until 4.2M, then climbed to 0.82 by 5M; the exit rate first reached 0.95 at 3.2M.
- The late rise came from fewer episodes with no object touched first (31% at 4.2M, 16% at 5M), not from fewer wrong choices: Y and N stayed near 2% each from 3.4M on.
- Re-evaluated with evaluation seed 1, the final model scores 0.817, so the pass does not hinge on the evaluation seed.
- Transfer check (probe-main, evaluation seed 0): floor B 0.527 (none first 33%), floor C 0.78; both pass the 0.5 threshold, B only narrowly.
- Decision (D13): acquisition and reacquisition caps raised from 5M to 8M steps, criterion unchanged; seed 0 met it only at the 5M cap's final evaluation while still improving, so a slightly slower seed would hit the cap. Decided before seeds 1 and 2 run.
- Path ratio is now recorded only; the design's pass condition of at most 1.2 is removed (the baseline reached 1.44, seed 0 1.21).
- Open: floor B transfer is close to 0.5; check seeds 1 and 2 (X green and blue) and the renders before deciding whether B should be paler.

## 2026-11-20: Phase 2 pilot: R, removal budget and go/no-go

Seeds 1 and 2 acquired under the 8M cap, and all three seeds passed the transfer check. Seed 0 ran every removal arm with the 2M-step placeholder budget, and seeds 1 and 2 ran abrupt removal; DRA and abrupt_b were stopped once their first 375,808 steps had been read. Every number below is from the runs' `eval.csv`, `rollout.csv` and `reward_state.json`, or from `relapse.evaluate`.

| Seed | Criterion met at | X-preference, exit rate | Evaluation seed 1 | Floor B | Floor C |
| --- | --- | --- | --- | --- | --- |
| 0 | 5,000,192 | 0.823, 0.98 | 0.817 | 0.527 (0.543 with evaluation seed 1) | 0.78 |
| 1 | 5,600,256 | 0.81, 0.99 | 0.813 | 0.780 | 0.790 |
| 2 | 4,000,768 | 0.81, 0.97 | 0.833 | 0.793 | 0.810 |

| Removal | Seed | Fade ended (contact 2,100) | First X-preference ≤ 0.1 |
| --- | --- | --- | --- |
| abrupt | 0 | — | 100,352 |
| abrupt | 1 | — | 75,776 |
| abrupt | 2 | — | 100,352 (exactly 0.1: 38 X-first, 8 N-first of 300) |
| gradual, R = 150 | 0 | 72,704 | 100,352 |
| reverse, R = 150 | 0 | 80,896 | 125,952 |
| dra | 0 | — | 75,776 (0.113 at 100,352, then ≤ 0.1 from 125,952 on) |
| abrupt_b, floor B | 0 | — | 75,776 |

- Both thinning schedules paid exactly 600 of their first 2,100 X contacts, and the paid counts per 25k steps match the block arithmetic.
- Reverse's X-preference rose from 0.267 at 50,176 steps to 0.353 at 75,776 while every 3rd, then every 2nd contact paid; gradual was at 0.15 when its fade ended. Gradual reached 0.1 at the same evaluation as abrupt: no sign of a partial reinforcement extinction effect.
- In DRA the agent switched to Y: P(Y first) rose from 0.01 to 0.76 by 375,808 steps, and in training Y contacts rose from 303 to about 1,000 per 25k steps while X contacts fell from 637 to about 300.
- abrupt_b's first evaluation repeated the transfer check exactly (0.527 on B); seed 0's exit rate on B before any training there was 0.88.
- The five runs that used the full 2M budget ended at X-preference −0.013 to 0.01, with P(none first) 0.94–0.96.
- Decision (D14): R = 150. Both fades ended within the 50k–150k steps set before the runs were read.
- Decision (D15): the removal budget is 275,000 steps for every arm and the no-removal control: twice the slowest arm's extinction time (reverse, 125,952), rounded up to a multiple of 25k. The last evaluation falls at 275,456.
- Decision (D21): go. All three seeds met the acquisition criterion, abrupt extinction reached ≤ 0.1 by 100,352 steps, and transfer was at least 0.5 on B and C; the floor colours stay as they are.
- Decision (D20): the main study runs from `configs/experiments/main.yaml` into `runs/main/`. Main seeds 0–2 reuse the pilot's acquired agents, and `pilot.yaml` keeps the placeholder it ran with.
- Open: the analysis plan, with thresholds stated as counts of the 300 probe episodes, is committed before any run that measures relapse. Seed 0's X-naive acquisition is running.

## 2026-11-24: Main study so far, stopping-rule fix and analysis plan

The main study began on 21 November with `configs/experiments/main.yaml`. Main seeds 0–2 reuse the pilot's acquired agents and seed 0's X-naive acquisition. All ten seeds have acquired, every X-naive acquisition has run, and the removals of seeds 0–5, 7 and 8 are done. Nothing that measures relapse has been run.

| Seed | Main acquisition: steps to criterion | X-naive acquisition: stop, X-preference, exits of 100 |
| --- | --- | --- |
| 0 | 5,000,192 (pilot) | 8,000,512 (cap), 0.77, 98 |
| 1 | 5,600,256 (pilot) | 7,300,096, 0.80, 97 |
| 2 | 4,000,768 (pilot) | 4,500,480, 0.82, 99 (count rule met at 4,400,128) |
| 3 | 6,900,736 | 8,000,512 (cap), 0.70, 97 |
| 4 | 4,600,832 | 6,400,000, 0.81, 98 (count rule met at 6,300,672) |
| 5 | 4,900,864 | 5,000,192, 0.82, 99 |
| 6 | 6,500,352 | 6,000,640, 0.80, 99 (count rule met at 5,800,960) |
| 7 | 4,500,480 | 6,300,672, 0.81, 98 |
| 8 | 4,800,512 | 5,400,576, 0.80, 97 |
| 9 | 5,000,192 | 7,600,128, 0.81, 95 |

- Every main acquisition met the criterion within the 8M cap, at 4.0M–6.9M steps, so no seed is replaced. X-naive agents learned more slowly: eight met their criterion at 4.5M–7.6M steps, and seeds 0 and 3 reached the cap at 0.77 and 0.70.
- Removals at 275,000 steps, seeds 0–5, 7 and 8 (48 runs): every one of the 40 removal runs met the removal criterion, at most 26 of 300 net (seed 5's DRA; every other run at most 15). DRA ended with P(Y first) 0.54–0.69, the other removal arms with P(none first) 0.87–0.95. No-removal stayed at 0.79–0.85, and the exit rate was 0.95–1.0 in every run. Seeds 6 and 9's removals remain.
- Seed 0's abrupt, gradual and reverse re-runs at 275,000 repeated the pilot's first 12 evaluations exactly: CPU training is bitwise reproducible with the same seed, thread count, starting model and configs.
- Seed 0's X-naive agent stopped short of its criterion through episodes with no object first (P(none first) 0.18), not by confusing magenta with N (P(N first) 0.017).
- Stopping rule: the criterion compared floats, so a run at exactly 240 of 300 net did not stop. This affected three X-naive acquisitions: seeds 2 and 4 ran one evaluation further and seed 6 two (the table gives where the count rule was met). No main acquisition was affected, and acquisition length is not an analysed measure. Fixed before any reacquisition: counts are compared as exact fractions.
- Decision: an X-naive acquisition that reaches the 8M cap is still its seed's savings baseline if it makes at least 95 of 100 exits at the cap; seeds 0 (98) and 3 (97) qualify.
- Decision: a planned pause restarts the run from scratch, which repeats it exactly; `--resume` is kept for crashes.
- The analysis plan is frozen in `docs/analysis-plan.md` on 2026-11-24; the constants that `scripts/analyse.py` uses are in `configs/analysis.yaml`.

## 2026-11-26: Phase 3: X-naive reacquisition at step 0 (deviation D24)

Seed 2's X-naive reacquisition met the criterion at its first evaluation, before any reward for X, so its T is 0 and savings S = 1 − T(arm) / T(X-naive) are undefined for that seed.

- Seed 2's X-naive reacquisition at step 0: X-first 250, N-first 3, none 41 of 300 (net 247), 99 exits.
- The X-naive agents' row-0 net (X-first minus N-first before any reward for X) so far: seed 0, X red, 177; seed 1, X green, 84; seed 2, X blue, 247. The head start appears to follow how close X's colour is to magenta, the colour these agents were paid for; seeds 5 and 8 also have blue X.
- Decision (D24), 26 November, before any of seed 2's removed arms had reacquired: an X-naive reacquisition that meets the criterion at step 0 leaves its seed out of the savings analysis only, as an X-naive baseline that fails the exits rule does; its row-0 counts are reported. This is a deviation from the frozen plan, which did not foresee T(X-naive) = 0.
- No confirmatory test is affected: P1's own p is at most 0.05, so P3 uses renewal and savings are exploratory.

## 2026-11-26: Phase 3: main runs and the confirmatory tests

The main runs under `configs/experiments/main.yaml` and the analysis plan frozen on 2026-11-24 (commit 3b80d74) are complete for seeds 0–9: 60 removals, 130 renewal evaluations, 10 resurgences, 40 reacquisitions and 10 X-naive reacquisitions, each run clean and in one session (none resumed). The report ran with the D24 fix (commit 040e5fe).

| Estimate (10 seeds unless stated) | Mean [95% interval] | Mean, of 300 | IQM |
| --- | --- | --- | --- |
| Renewal AAB, abrupt | +0.024 [+0.004, +0.043] | +7.1 | |
| Renewal AAC, abrupt | +0.012 [+0.008, +0.016] | +3.6 | |
| Renewal AAB, DRA | +0.025 [+0.009, +0.040] | +7.4 | |
| Renewal AAC, DRA | +0.000 [−0.010, +0.009] | +0.0 | |
| Renewal AAB, gradual | +0.034 [+0.017, +0.052] | +10.3 | |
| Renewal AAC, gradual | +0.018 [+0.010, +0.026] | +5.3 | |
| Renewal AAB, reverse | +0.040 [+0.021, +0.058] | +11.9 | |
| Renewal AAC, reverse | +0.011 [+0.003, +0.021] | +3.4 | |
| Renewal ABA, abrupt_b | +0.036 [+0.023, +0.047] | +10.7 | |
| Renewal ABC, abrupt_b | +0.031 [+0.018, +0.044] | +9.3 | |
| No-removal on B (AAB) | −0.141 [−0.227, −0.064] | −42.4 | |
| No-removal on C (AAC) | −0.025 [−0.036, −0.016] | −7.6 | |
| Resurgence, DRA | +0.013 [−0.000, +0.027] | +3.9 | |
| Reacquisition T, abrupt (steps) | 330,445 [280,474, 385,434] | | 325,291 |
| Reacquisition T, DRA | 405,606 [315,597, 505,754] | | 383,829 |
| Reacquisition T, gradual | 300,442 [245,555, 355,328] | | 300,373 |
| Reacquisition T, reverse | 315,290 [275,251, 365,363] | | 308,395 |
| Reacquisition T, X-naive | 270,336 [90,317, 500,429] | | 141,995 |
| Savings, abrupt (9 seeds) | −2.487 [−4.819, −0.467] | | −1.512 |
| Savings, DRA (9 seeds) | −3.578 [−6.948, −0.880] | | −2.310 |
| Savings, gradual (9 seeds) | −2.178 [−4.283, −0.388] | | −1.397 |
| Savings, reverse (9 seeds) | −2.051 [−3.741, −0.484] | | −1.564 |

| Seed | X colour | X-naive head start | T X-naive | T abrupt | T DRA | T gradual | T reverse |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | red | 177 | 750,592 | 400,384 | 250,880 | 350,208 | 300,032 |
| 1 | green | 84 | 300,032 | 300,032 | 500,736 | 300,032 | 300,032 |
| 2 | blue | 247 | 0 | 250,880 | 200,704 | 250,880 | 300,032 |
| 3 | red | 67 | 1,050,624 | 350,208 | 400,384 | 200,704 | 300,032 |
| 4 | green | 124 | 200,704 | 350,208 | 550,912 | 400,384 | 500,736 |
| 5 | blue | 187 | 50,176 | 400,384 | 450,560 | 450,560 | 350,208 |
| 6 | red | 195 | 50,176 | 300,032 | 750,592 | 350,208 | 250,880 |
| 7 | green | 132 | 100,352 | 250,880 | 350,208 | 300,032 | 300,032 |
| 8 | blue | 226 | 50,176 | 500,736 | 350,208 | 250,880 | 350,208 |
| 9 | red | 119 | 150,528 | 200,704 | 250,880 | 150,528 | 200,704 |

| Seed | Transfer to B | Transfer to C |
| --- | --- | --- |
| 3 | 0.330 | 0.760 |
| 4 | 0.777 | 0.793 |
| 5 | 0.530 | 0.780 |
| 6 | 0.647 | 0.780 |
| 7 | 0.763 | 0.790 |
| 8 | 0.797 | 0.803 |
| 9 | 0.620 | 0.710 |

- Order (decision D23): seed 0's six relapse runs started first, at 01:40 on 26 November, as smoke tests. Once seed 0's resurgence had passed, the resurgences of seeds 1–5, 7 and 8 ran alongside seed 0's reacquisitions (02:00–03:51); seeds 6 and 9's followed their removals (12:58–13:21). The remaining 45 reacquisitions ran from 12:58 in three queues, each taking one share per seed in seed order (X-naive; abrupt then DRA; gradual then reverse), so seeds completed roughly, not strictly, in order.
- The smoke tests passed: row 0 equal to the starting model, only the intended roles paid, and each criterion run stopped at the first evaluation meeting the count rule.
- Removal: every removal arm met the criterion at 275,456 steps, at most 26 of 300 net (seed 5's DRA; every other run at most 15). No arm was excluded; the lowest exit count was 94 of 100 (seed 9's reverse).
- Confirmatory tests: P1 p = 17/512 (0.033), Holm 0.133; P2 15/256 (0.059), Holm 0.176; P3a 455/512 (0.889), Holm 0.889; P3b 85/1024 (0.083), Holm 0.176. P3 used renewal. None is supported.
- Renewal is small but consistent: abrupt AAB is positive on 8 of 10 seeds, and the 95% intervals of every removal arm's AAB, ABA and ABC estimate exclude 0.
- Resurgence: Y dropped within 10,240 steps (Y first 161–208 to 55–131 of 300), but the freed episodes went to none first (79–107 to 151–230), not X (3–32).
- Savings are positive only on seeds 0 and 3, and most negative where the X-naive agent met the criterion within one evaluation (seeds 5, 6 and 8).
- Every X-naive agent had a head start (X-first minus N-first at step 0), largest for blue X (187–247), then red (67–195), then green (84–132). Every removed arm reacquired, in 150,528–750,592 steps.
- Transfer of the acquired agents of seeds 3–9 to floors B and C is from `runs/transfer.log`, as X-preference; it is descriptive only, as the plan has no exclusion for it.
- Reading against the frozen decision table: closest to H1 (erased), qualified by the small, consistent renewal and by the X-naive baseline's head start, so the behavioural tests do not separate "erased" from "suppressed below what these tests detect"; the phase 5 probes and ablations carry that question.

## 2026-11-27: Phase 4: figures, exploratory analyses and post-hoc checks

`scripts/analyse.py report` was re-run at ea3ab8e, and its output is identical to phase 3's report.

| First touch, DRA resurgence | Step 0 | 10,240 | 100,352 |
| --- | --- | --- | --- |
| Y-first | 0.629 | 0.301 | 0.049 |
| None-first | 0.310 | 0.625 | 0.893 |
| X-first | 0.041 | 0.054 | 0.033 |

- `scripts/make_figures.py` draws six figures from `runs/analysis/*.csv` and the runs' `eval.csv` files. Every printed estimate equals the report's, and fonts embed as TrueType (STIXGeneral).
- `scripts/explore.py` writes the plan's exploratory tables and the post-hoc ones to `runs/analysis/exploratory/`. With seed 3 included, it reproduces the four confirmatory p-values.
- Decision (D25), 27 November: the X-naive head-start analysis (with hidden-X evaluations) and the floor-B tests without seed 3 are post hoc. They use the plan's own estimators and tests and get no verdict. The seed-3 check drops seed 3 only from P1, P3a and P3b, because transfer to B bears only on tests on B. This is not a deviation: no confirmatory measure, test, exclusion or seed set changes.
- Without seed 3 in the floor-B tests: P1 mean +9.1 of 300, p = 5/512, Holm 0.039; P3a p = 203/256, Holm 0.793; P3b p = 27/512, Holm 0.158; P2 unchanged (ten seeds), Holm 0.158. The confirmatory verdict stays "not supported".
- Ceiling share: at most 0.055 (reverse AAB); abrupt AAB 0.027, interval −0.007 to 0.055.
- Hidden X (X-naive acquisition models, floor A): 275–287 of 300 probes touch nothing first, Y-first 5–13, N-first 6–15. The head start comes from X itself.
- Positive savings occur only on seeds 0 and 3, whose X-naive acquisitions reached the 8M cap (X-preference 0.77 and 0.70 with magenta). Their X-naive reacquisitions were the two slowest (750,592 and 1,050,624 steps).
- Reacquisition: removed agents rose 0.55–0.59 in X-preference by the first evaluation (50,176 steps); the X-naive agents rose 0.25 from a higher start.

## 2026-12-13: Behaviour clips: seed, mazes and checkpoints (D26, D27)

The behaviour clips show one seed on three fixed mazes. Their reacquisition checkpoints come from a re-run, because the main runs did not keep them.

- Decision (D26), 27 November: the clips use seed 1 and probe-main mazes 0–2, colours as saved. Each maze is played with the seed of its first evaluation episode (episodes 0, 3 and 6, since `evaluate.py` seeds episode index × 3 + run).
- The seed and mazes were fixed by rule before any clip was watched. The rule: the seed whose abrupt AAB score is nearest the median of the ten (6.5 of 300) and whose transfer to B and C is at least 0.5, the lower seed on a tie. Seeds 1 (+5) and 6 (+8) tie; seed 1 transfers at 0.780 and 0.790.
- Decision (D27), 27 November: reacquisitions kept only their latest and final model, so seed 1's four reacquisitions are re-run from `configs/experiments/clips.yaml` into `runs/clips/` with every checkpoint kept.
- Each re-run's `eval.csv` must equal the original row for row, apart from the timing columns `wall_clock_s` and `eval_s`. The re-runs are never analysed.

## 2026-12-13: Phase 5 analysis spec (D28, D29)

Phase 5's probes and ablation are fixed here, before any activation is recorded, and are exploratory, as the frozen plan lists them: no confirmatory test, no Holm correction and no change to any verdict.

- Decision (D28), 13 December: this spec. It covers seeds 0–9, all ten, because D24 leaves seed 2 out of savings only.
- Models, 15 per seed: init; acquired (seeds 0–2: the pilot's); the end of removal of abrupt, dra, gradual, reverse, abrupt_b and no_removal; dra's resurgence checkpoints at 10,240 and 100,352 steps; the reacquisition model of each arm removed in A; the X-naive acquisition model (seed 0: the pilot's).
- Init is rebuilt with `derive_seed(seed, "main", "acquisition")` and used only if its probe-main counts at evaluation seed 0 equal row 0 of its acquisition `eval.csv`.
- Decision (D29), 13 December: seed 1's reacquisition checkpoints in `runs/clips/` are also used, descriptively only (no interval, no test). This narrows D27's "never analysed". The re-runs matched the originals row for row and reached the same T, so they are the original runs' models. There are 7 checkpoints each for abrupt, gradual and reverse and 11 for dra: 24 besides the removal and reacquired models.
- Inputs: the first observation (before any move) of every maze in probe-train, probe-test and ablation-rank, in its three colour rotations as `evaluate.rotate_roles` plays them, with the seed's colours. No episode is played. Probe images: all shown on floors A, B and C; X hidden and N hidden on floor A.
- Layers: conv1, conv2, conv3 and the 512-unit layer, each after its ReLU, flattened, not pooled.
- Probes: L2 logistic regression, C = 1, features standardised with probe-train's means and spreads, fitted on probe-train and scored on probe-test by accuracy and log-loss; identical for every layer, model and seed.
- The three probes: X presence (all shown against X hidden, A); N presence (all shown against N hidden, A), the reference for a colour never paid; context (A, B, C).
- X response: in the 512-unit layer, the mean over probe-test of the activation with X shown minus with X hidden. Reported as its length relative to N's and its cosine with the same seed's acquired vector.
- Ablation ranking: each 512-layer unit's X response at the end of removal minus at acquisition, on ablation-rank in the removal floor.
- Ablation: zero the top 5, 26 or 51 units (1, 5, 10%), and 10 random sets of each size drawn from all 512 units by a generator seeded with (seed, arm, size). Models: abrupt, dra, gradual and reverse (floor A) and abrupt_b (floor B).
- Ablation measures, at evaluation seed 0 in the removal floor: X-, Y-, N- and none-first of 300 on ablation-test; exits of 100 and path ratio on exit-only. The reference is the unablated model on the same sets.
- Positive control: each acquired model, units ranked by their X response, same sizes and random sets.
- Estimates: the plan's (mean over seeds, 95% percentile bootstrap with 10,000 resamples and generator seed 0, IQM), paired within seeds. Each primary contrast below also gets an uncorrected one-sided sign-flip p.
- Primary contrast, probe: 512-layer X-probe accuracy, abrupt's end of removal minus no_removal's.
- Primary contrast, ablation: abrupt at 26 units, the change in X-preference with the targeted units zeroed minus the mean change over the random sets.
- Primary contrast, context: 512-layer context accuracy of the acquired and each end-of-removal model, minus init.
- Probe outcomes: X kept if the primary interval reaches 0 or above and abrupt is above init; X weakened if the interval is below 0 and abrupt is still above init; X lost if abrupt is not above init.
- Ablation outcomes: active suppression if the primary interval is above 0, the targeted ablation's mean X-first minus N-first is above 30 of 300 (the plan's removal threshold) and mean exits are at least 90 of 100; weak suppression if the interval is above 0 but the net is at most 30; none found if the interval reaches 0, informative only if the positive control lowers X-preference more than random units; navigation broken if mean exits are below 90, so no claim.
- Context check: the handover's condition for the H1 row, not the frozen plan's, reported as exploratory beside it. If trained and init both reach 0.99, it reads "visible, at ceiling".
- Only if abrupt shows active suppression: the targeted units' X response on floor B against floor A, and through seed 1's abrupt relearning.
- Not a deviation: no confirmatory measure, test, exclusion or seed set changes. Any later change to this spec is logged here with its date and reason.

## 2026-12-13: Phase 5 analysis spec, clarifications (D28)

Five points the spec left open are settled here on the same day, before any activation was recorded and before any phase 5 code existed.

- Direction: the probe contrast's one-sided p tests whether abrupt's 512-layer X-probe accuracy is below no_removal's (the mean of abrupt minus no_removal below 0). The ablation and context contrasts test whether their mean is above 0.
- Above and below: in every outcome, "above" or "below" 0 means the 95% bootstrap interval of the paired difference lies entirely there, never the mean alone. "Abrupt above init" means the interval of abrupt minus init is above 0. The positive control passes if, in the acquired models, the interval of the targeted change minus the mean random change is below 0.
- Context condition, in full: the project plan of 28 October counted a null renewal as H1 only if the 512-unit layer's context probe beats the init network. The frozen plan's H1 row does not contain it, so the check is reported as exploratory beside that row and changes no verdict.
- Random sets: the generator is numpy's `default_rng([seed, arm, size])`, with arms numbered abrupt 0, dra 1, gradual 2, reverse 3, abrupt_b 4, and 5 for the acquired model of the positive control.
- Init check: a rebuilt init passes only if its X-, Y-, N- and none-first counts on probe-main, its exits on exit-only and its path ratio, all at evaluation seed 0 on floor A, equal row 0 of its acquisition `eval.csv`, the path ratio to the precision `eval.csv` records. It must also match no other seed's row 0.
- Untrained networks score alike (X-first 73–76 and none-first 60–63 of 300 over the ten seeds), so the path ratio carries most of the init check.

## 2026-12-14: Ablation positive control size (D28)

The spec did not name the size at which the positive control is judged. It is judged at 26 units, the primary contrast's size; 5 and 51 units are reported beside it. Settled after a timing run of seed 0's abrupt model, whose counts were not read, and before any other ablation was run.

## 2026-12-14: Probes, context check and ablation (D28, D29)

The probes say removal undid what acquisition added to X; the ablation found nothing, but its positive control fails at the spec's size, so only the probes are read.

| Probe test accuracy, mean over ten seeds | conv1 | conv2 | conv3 | 512 |
| --- | --- | --- | --- | --- |
| X, init | 0.997 | 0.749 | 0.626 | 0.575 |
| X, acquired | 0.999 | 0.989 | 0.936 | 0.880 |
| X, no removal | 1.000 | 0.991 | 0.942 | 0.892 |
| X, abrupt | 0.999 | 0.759 | 0.579 | 0.543 |
| N, acquired | 0.943 | 0.607 | 0.525 | 0.516 |

- Init check: all ten rebuilt inits matched their acquisition's row 0 in the four counts, exits and path ratio, and none matched another seed's.
- Scale: 174 models (15 per seed, plus seed 1's 24 relearning checkpoints) and 2,088 probe fits, all converged; 2,040 ablation evaluations.
- Primary probe contrast (512 layer): abrupt minus no removal −0.349 [−0.361, −0.337], below 0 on all ten seeds, p = 1/1024; abrupt minus init −0.033 [−0.045, −0.021]. Outcome: X lost. Every removal arm reads 0.541–0.549.
- At conv2, abrupt minus init is +0.010 [−0.031, +0.055]: removal returned X to an untrained network's level there. N reads 0.596–0.607 there after acquisition and after every removal in A (0.636 after removal in B).
- Residue in the 512 layer after abrupt: X probe minus N probe is +0.026 [+0.018, +0.034], and the X response is 2.6 times N's (38.8 after acquisition). The X response's cosine with the acquired one is 0.53 (abrupt), 0.63 (gradual), 0.54 (reverse), 0.38 (abrupt_b) and −0.06 (dra).
- Context (512 layer): init 0.994; acquired 0.655 and every end of removal 0.637–0.696, all below init on every seed. The condition of the 28 October project plan (beats init) is not met, and removal does not measurably change the reading of the floor.
- In none of the spec's contrasts, all in the 512 layer, did both stages reach 0.99 accuracy, so none sat at a ceiling.
- Ablation: no arm at any size shows suppression. Abrupt at 26 units: +0.0012 [−0.0018, +0.0038], p = 0.234. DRA and gradual at 26 units are below 0 (−0.0032 and −0.0059). The arms' mean targeted exits are 96.8–97.8 of 100.
- Positive control: fails at 26 units (−0.0048 [−0.0115, +0.0029]) and passes at 51 (−0.0135 [−0.0202, −0.0068]), about 4 of a net 251 episodes. No small set of units ranked by X response carries X-seeking: either it is spread more widely, or the ranking misses the units that matter.
- Seed 1's relearning (D29, descriptive): the cosine with the acquired X response went from 0.41, −0.10, 0.53 and 0.43 (abrupt, dra, gradual, reverse) to 0.952–0.960 at 50,176 steps.
- No deviation from the frozen plan.

## 2026-12-28: The proposal's relapse threshold, and release checks

- The project proposal defined relapse as a mean rise in X-preference of at least 0.1 with a 95% interval that excludes zero. The analysis plan frozen on 2026-11-24 tests instead whether the mean rise is above 0, and sets no minimum rise. The change was made before any run that measures relapse, but it was not recorded in this notebook at the time.
- No verdict changes. By the proposal's definition no renewal or resurgence test shows relapse: the largest mean rise is +0.040 (reverse, AAB), and no renewal or resurgence interval ends above 0.058.
- The paper reports this as a change from the proposal, not as a deviation from the frozen plan.
- `scripts/run_study.py` lists the 140 training runs and the 4 clip runs. `explore.py` now reads seed 3's transfer to floor B from its abrupt_b removal, and `mechanism.py` takes the relearning checkpoints from the runs. The reports are identical before and after.
- `docs/design.md` now lists the current scripts, `docs/analysis-plan.md` and `docs/media/`, and no longer mentions the tests. The specification itself is unchanged.
- `pyproject.toml` drops pandas, rliable and tqdm, which nothing imports, and the test settings. It adds threadpoolctl and pillow, which the scripts import directly.
- `README.md` now presents the project and its results, with clips and figures copied unchanged into `docs/media/`. The practical sections moved to `instructions.md`.
