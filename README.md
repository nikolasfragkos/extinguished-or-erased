# Extinguished or Erased?

This repository tests whether behaviour that further training removes from a deep reinforcement-learning agent is erased, or only suppressed and able to return. A PPO agent in procedurally generated pixel mazes learns to collect an object X. Copies of it then have X-seeking removed by abrupt extinction, by rewarding an alternative (DRA), or by gradually thinning the reward, with a reverse-order control. Renewal, resurgence and reacquisition tests measure whether X-seeking returns, and probes and ablations look inside the network.

## Install

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e ".[dev]"
```

This project is in development.
