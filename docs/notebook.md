# Notebook

## 2026-11-10: Upstream baseline at 64×64

Single-goal runs of `scripts/baseline_upstream.py` with Brown and Young's PPO settings, one seed each; upstream trains at 128×128 for 3.01M steps. The table gives the mean training-episode return, and success and path ratio at 3M.

| Run | 0.5M | 1M | 2M | 3M | Success, path ratio |
| --- | --- | --- | --- | --- | --- |
| Upstream, red_cross/red_diamond/blue_diamond, 128×128 | −13 to −14 | −3 to −5 | −0.6 | +0.3 | — |
| red_ring, 128×128, seed 0 | −14.3 | stopped at 0.6M (−8.4) | | | — |
| red_square, 64×64, seed 0 | −15.4 | −14.2 | −5.7 | −0.6 | 0.98, 1.44 |
| red_ring, 64×64, seed 1 | −14.7 | −12.8 | −8.6 | −1.8 | 0.92, 2.94 |

- At 64×64 learning starts about 1–1.5M steps later than upstream; the 128×128 run tracked upstream, so the pipeline is sound.
- Neither 64×64 run met the competence thresholds (success ≥ 0.95, path ratio ≤ 1.2) by 3M.
- A 3.01M-step run at 64×64 took about 5.5 h with three runs sharing the CPU; 128×128 is 4–5× slower.
- The design's 1M-step acquisition cap looks too short at 64×64.
- `make_vec_env` puts its `Monitor` inside `wrapper_class`, so the `TimeLimit` goes in the environment factory; otherwise timed-out episodes are not counted.
- Decision: keep NatureCNN for comparability with Brown and Young; acquisition and reacquisition caps raised to 5M steps, evaluated every 100k and 50k steps; expected compute about 150–250M steps.
