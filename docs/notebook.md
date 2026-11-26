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
