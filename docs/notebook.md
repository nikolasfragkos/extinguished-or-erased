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
