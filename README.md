# Extinguished or Erased?

When further training stops a deep reinforcement-learning agent from seeking an object, is the behaviour erased, or only suppressed and able to come back?

Course project, Advanced Topics in Artificial Intelligence, School of ECE, NTUA, 2026-27 · Nikolas Fragkos.

<table>
  <tr>
    <th width="25%">Learned: goes to X</th>
    <th width="25%">Removed: ignores X</th>
    <th width="25%">New floor: still ignores X</th>
    <th width="25%">X pays again: goes back to X</th>
  </tr>
  <tr>
    <td><img src="docs/media/s1_acquired_A_maze1.gif" width="205" alt="On a white floor, the trained agent goes to the green X, then to the exit"></td>
    <td><img src="docs/media/s1_abrupt_removed_A_maze1.gif" width="205" alt="After abrupt removal, the agent walks past X straight to the exit"></td>
    <td><img src="docs/media/s1_abrupt_test_B_maze1.gif" width="205" alt="On a yellow floor, the same agent still walks past X straight to the exit"></td>
    <td><img src="docs/media/s1_abrupt_reacquisition_A_maze1.gif" width="205" alt="After X pays again, the agent goes to X, then to the exit"></td>
  </tr>
  <tr>
    <td>X first in 245 of 300 episodes</td>
    <td>X first in 10 of 300</td>
    <td>X first in 15 of 300</td>
    <td>X first in 164 of 300 after 50,176 steps</td>
  </tr>
</table>

Seed 1 (one of ten separately trained agents) in one maze; the counts cover that seed's 300 test episodes. X is green, Y blue, N red, the exit cyan and the agent grey.

## Highlights

- **Removal worked.** X-preference, which is 0 when the agent does not favour X, fell from about 0.81 to about 0.02 or less in all five removal groups. The agents still reach the exit in 97 to 98% of mazes.
- **Very little came back.** No 95% interval for renewal or resurgence ends above 0.058, and none of the four confirmatory tests is supported after Holm correction.
- **Inside the network** (exploratory). A linear probe on the last hidden layer detects X with accuracy 0.88 after learning and 0.54 after abrupt removal. An untrained network gives 0.58, and chance is 0.50.
- **Closest to erasure, not proof of it.** A small trace of X remains.
- **Scale.** 10 seeds, 140 training runs and 150.1 million steps, all on a laptop CPU, with the analysis plan frozen before any relapse test.

## The idea

Animals whose behaviour is extinguished often relapse, which suggests that extinction hides the behaviour and does not delete it. There are three classic ways back:

- **Renewal:** the behaviour returns when the setting changes.
- **Resurgence:** it returns when a replacement reward stops.
- **Reacquisition:** it is relearned quickly when the old reward returns.

| Hypothesis | What removal does | What it predicts |
| --- | --- | --- |
| **H1, erased** (as in Rescorla-Wagner learning) | Overwrites the value of X | Nothing returns |
| **H2, suppressed** (Bouton) | Adds new learning tied to the context; the original survives beneath it | X-seeking returns, whatever the removal procedure |
| **H3, latent causes** (Gershman et al.) | An abrupt change is stored as a new situation and leaves the old learning intact; a gradual change edits it | Less relapse after gradual removal |

## The experiment

<p align="center">
  <img src="docs/media/trajectory_paper.png" width="860" alt="Paths of seed 1's agents in three mazes at seven stages: X is touched after learning, ignored after removal and on new floors, and sought again in two of three mazes after relearning"><br>
  <sub><em>Seed 1. Titles give stage and floor (A, B, C); rings mark the first object touched; 10k and 50k are training steps; X-naive was never paid for X.</em></sub>
</p>

- **The maze:** 8×8 cells, a new layout every episode, seen as a 64×64-pixel image. Each step costs 0.1. An episode ends at the exit or after 200 steps.
- **The context** is the floor colour: A is white, B yellow, C lavender.
- **The objects:** X pays +1 during learning, Y can replace it, and N never pays.
- **Touching X does not end the episode.** If it did, an agent could keep going to an unpaid X just to stop paying step costs, and extinction would never be real.

```mermaid
flowchart TD
    learn["Learn X on floor A"]
    learn --> abrupt["Abrupt"]
    learn --> dra["DRA"]
    learn --> gradual["Gradual"]
    learn --> reverse["Reverse"]
    learn --> abruptb["Abrupt on floor B"]
    learn --> control["Control: X keeps paying"]
    abrupt & dra & gradual & reverse & abruptb & control --> copies(["A separate copy for each test"])
    copies --> renewal["Renewal: new floor, no training"]
    copies --> resurgence["Resurgence: Y stops paying (DRA only)"]
    copies --> reacquisition["Reacquisition: X pays again (four groups removed on A)"]
    renewal & resurgence & reacquisition --> inside["Look inside the network: probes and ablation"]
```

A control group keeps being paid for X. The other five groups lose it in one of these ways:

- **Abrupt:** X stops paying.
- **DRA** (differential reinforcement of alternative behaviour): X stops paying and Y starts.
- **Gradual:** X pays less and less often, then never.
- **Reverse:** the same payments as gradual, in the opposite order.
- **Abrupt on floor B:** as abrupt, but on a different floor.

## How it is measured

One number separates an agent that seeks X (about 0.81) from one that does not (about 0):

```math
\text{X-preference} = \frac{\#(\text{X first}) - \#(\text{N first})}{300}
```

```math
\text{relapse score} = \text{X-preference}_{\text{test}} - \text{X-preference}_{\text{end of removal}}
```

- **X first** and **N first** count the test episodes, of 300, in which the agent touches that object before any other. X, Y and N are always equally far from the start.
- X-preference runs from −1 to 1. A relapse score above 0 means that some X-seeking returned.

## How the agent learns

Rewarded X episodes from the original learning are never replayed during removal. The agent uses PPO, which learns only from its latest 1,024 steps and keeps no replay buffer. This is consistent with the result, but it is not its proven cause. PPO maximises:

```math
L(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta)\hat{A}_t,\ \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]
```

- $\theta$ is the network's weights, and $\mathbb{E}_t$ is the average over the collected steps.
- $r_t(\theta)$ is how likely the new policy is to take the recorded action, divided by how likely the old policy was.
- $\hat{A}_t$ is how much better that action turned out than expected.
- $\epsilon$ is 0.2: moving the ratio more than 20% from 1 earns no extra credit, which keeps updates small.

## Results

### Removal worked, and little came back

<p align="center">
  <img src="docs/media/fig1_phases.png" width="860" alt="X-preference in five removal groups: about 0.8 after learning, near 0 after removal and below 0.06 on average in every test"><br>
  <sub><em>Circles are seeds, filled markers means with 95% intervals, crosses the control. Letters are floors; Resurg. 10k is 10,240 steps after Y stops paying.</em></sub>
</p>

- All five groups end removal at a mean X-preference of 0.01 to 0.02.
- The control still seeks X on the new floors (0.68 on B, 0.79 on C), so a return there would be visible.

### No confirmatory test was supported

<p align="center">
  <img src="docs/media/fig2_relapse.png" width="520" alt="Relapse scores for every renewal test and for resurgence, with every mean between 0 and 0.04"><br>
  <sub><em>Circles are seeds, filled markers means with 95% intervals. P1 and P2 mark two of the tests below; AAB to ABC are explained under the table.</em></sub>
</p>

| Test | Mean, of 300 episodes | Seeds above 0, of 10 | p | Holm p | Supported |
| --- | --- | --- | --- | --- | --- |
| P1: X-seeking returns on a new floor after abrupt removal | +7.1 | 8 | 0.033 | 0.133 | No |
| P2: X-seeking returns after DRA when Y stops paying | +3.9 | 7 | 0.059 | 0.176 | No |
| P3a: more return after abrupt than after gradual removal | −3.2 | 4 | 0.889 | 0.889 | No |
| P3b: more return after reverse than after gradual removal | +1.6 | 7 | 0.083 | 0.176 | No |

One check made after the results were known points the other way. Seed 3's agent carried X-seeking over to floor B poorly even before removal (X-preference 0.33, below the 0.5 the design asked for). Without that seed, P1's Holm p is 0.039, with a mean rise of 9.1 of 300 episodes. The frozen plan had no rule for leaving it out, so the verdict stays 'not supported', but a small renewal effect is possible.

- AAB, AAC, ABA and ABC name the floors of learning, removal and test, in that order. P1, P3a and P3b use AAB.
- After removal on A, the mean rises on floor B are small, 0.024 to 0.040, but their intervals exclude zero.

### Taking the replacement away did not bring X back

<p align="center">
  <img src="docs/media/fig4_resurgence.png" width="520" alt="After Y stops paying, Y-first falls from 63% to 5%, touching nothing rises to 89% and X-first stays at 3 to 5%"><br>
  <sub><em>Share of episodes by first object touched after Y stops paying. None means no object; the dotted line marks test P2; bands are 95% intervals.</em></sub>
</p>

<table align="center">
  <tr>
    <th>Y pays: goes to Y</th>
    <th>10,240 steps after Y stops paying: straight to the exit</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/media/s1_dra_removed_A_maze1.gif" width="205" alt="While Y pays, the agent goes to the blue Y, then to the exit"></td>
    <td align="center"><img src="docs/media/s1_dra_resurgence_A_maze1.gif" width="205" alt="After Y stops paying, the agent goes straight to the exit, touching nothing"></td>
  </tr>
  <tr>
    <td align="center">Y first in 180 of 300 episodes</td>
    <td align="center">Nothing touched in 208 of 300</td>
  </tr>
</table>

- Over ten seeds, Y-first fell from 63% to 30% in those 10,240 steps, while X-first went only from 4.1% to 5.4%.
- The agents stopped visiting objects; they did not go back to X.

### X is relearned quickly, but so is a new object (exploratory)

<p align="center">
  <img src="docs/media/fig5_reacq_curves.png" width="860" alt="Relearning curves: every removed agent climbs from about 0 to 0.8, while the X-naive agents start between 0.2 and 0.8"><br>
  <sub><em>Each line is a seed; its marker shows where it met the criterion. X-naive agents were never paid for X; squares hit the 8M-step cap in earlier training.</em></sub>
</p>

<p align="center">
  <img src="docs/media/fig6_headstart.png" width="520" alt="Every X-naive agent prefers X before being paid for it, usually most strongly when X is blue"><br>
  <sub><em>X-naive agents' preference for X before it paid (head start), by X's colour (a) and against steps to learn, T (b). Numbers are seeds.</em></sub>
</p>

- Removed agents needed 300,000 to 406,000 steps on average, against 4.0 to 6.9 million for the original learning.
- Agents never paid for X needed 270,000 on average, and preferred X before being paid for it. Fast relearning is therefore not evidence of a hidden memory.

### The last layer mostly loses X (exploratory)

<p align="center">
  <img src="docs/media/fig7_probes_by_layer.png" width="860" alt="Probe accuracy by layer: after abrupt removal, X detection falls to an untrained network's level from the second layer on"><br>
  <sub><em>Accuracy of a linear probe for X, N or the floor, from the first layer (conv1) to the last (512 units). Acquired means after learning.</em></sub>
</p>

<p align="center">
  <img src="docs/media/fig8_ablation.png" width="520" alt="Switching off targeted units changes X-preference by less than 0.01 on average in every removal group"><br>
  <sub><em>Switching off 5, 26 or 51 chosen units, compared with random ones; zero means no difference. Acquired is the positive control.</em></sub>
</p>

- **A small trace remains.** After abrupt removal, the X probe still beats the N probe by 0.026, with a 95% interval of 0.018 to 0.034.
- **The ablation is weak evidence.** Switching off the units most likely to suppress X-seeking did not bring it back. But the method failed its positive control at its primary size, 26 units, and passed only at 51.

## What it means

- **H1, erased:** closest to the results, but not proven.
- **H2, suppressed:** not supported, but not ruled out.
- **H3, latent causes:** no sign of it, but weakly tested, because abrupt removal left so little relapse to reduce.

## Limitations

- A small trace of X remains, in behaviour and in the network.
- Relearning has no clean baseline, because the comparison agents already preferred X.
- The ablation failed its own control at its primary size.
- The study covers one algorithm and one small maze task.
- Ten seeds may miss small effects.

## Quick start

With Python 3.12 and no GPU, this lists every training run without starting any:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python scripts/run_study.py --dry-run
```

Trained agents are not included. [instructions.md](instructions.md) explains how to train them and reproduce every result, and what it costs.

## Repository layout

```text
├── instructions.md   install, reproduce, cost
├── configs/          every setting of the study
├── data/mazes/       the six fixed maze sets
├── docs/             specification, analysis plan, notebook, media
├── scripts/          training, analysis, figures, clips
└── src/relapse/      environment, rewards, training, evaluation
```

## References

- Bouton, [Context and Behavioral Processes in Extinction](https://doi.org/10.1101/lm.78804), *Learning & Memory*, 2004. The source of H2 and the renewal tests.
- Gershman, Blei and Niv, [Context, Learning, and Extinction](https://doi.org/10.1037/a0017808), *Psychological Review*, 2010. The latent-cause theory behind H3.
- Gershman et al., [Gradual Extinction Prevents the Return of Fear: Implications for the Discovery of State](https://doi.org/10.3389/fnbeh.2013.00164), *Frontiers in Behavioral Neuroscience*, 2013. The gradual and reverse procedures.
- Brown and Young, [Understanding Goal Generalisation in Sequential Reinforcement Learning](https://arxiv.org/abs/2605.23565), arXiv:2605.23565, 2026. The maze code, network and PPO settings.
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), arXiv:1707.06347, 2017. The learning algorithm.
- Alain and Bengio, [Understanding Intermediate Layers Using Linear Classifier Probes](https://arxiv.org/abs/1610.01644), arXiv:1610.01644, 2016. The probing method.

## Licence and citation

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
