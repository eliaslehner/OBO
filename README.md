# OBO · One Bond Over

<img align="right" src="web/graphene.webp" width="32%" alt="Four silicon atoms forming a Y in a model of graphene">

**Elias Lehner · TU Wien**

[Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) · Challenge 3.18

I trained a graph network to choose where to aim a simulated electron beam and how much exposure to use. On a four-atom target it had never seen, the submitted agent completed **3,541 of 4,000 builds**. It damaged 99 fewer sheets than the dose-aware baseline, at a cost of 2.08 extra exposure units per attempt on average.

[Two-minute film](web/AtomFab-Overview.mp4) · [Project summary](web/AtomFab-Hackathon-Summary.pdf) · [Graph policy and replay](submission/fabrication.zip) · [Demo notebook](submission/OBO.ipynb)

## Follow an atom through the simulation

Download and extract the [repository ZIP](https://github.com/eliaslehner/OBO/archive/refs/heads/main.zip). Open [web/index.html](web/index.html) locally in Chrome or Edge. **View the seven shots** opens the Y replay at shot three. The beam aims at site 19, yet the atom moves from 20 to 11. Use the arrows to compare placements or play the film with English captions.

The site shows three simulation studies. Moving the Y by one bond changed the starting distribution and raised a planner’s completion rate from 78.53% to 88.05%. The **Transfer** chapter examines the learned policy across shapes. **Beam timing** shows the corrected, separate physical-rate comparison. The website reports those studies in context. The runnable submission below covers the graph policy on C1.

## Compare the submitted agent with the baselines

Extract [fabrication.zip](submission/fabrication.zip) and open `report.html` offline. In episode 5 the learned agent completes C1 in three shots while the dose-aware controller damages the sheet. In episode 4 the learned agent damages the sheet and the baseline succeeds.

All four controllers faced the same 4,000 fresh scenarios with 200 distinct starts. C1 requires silicon at sites 1, 3, 5 and 9 on a 3 × 2 sheet. Each trial starts three exchanges from the target and allows 18 shots and 32 synthetic exposure units. Accuracy credits individual sites. Completion requires all four.

| Controller | Exact builds | Mean accuracy | Damage | Mean exposure | Mean shots |
|---|---:|---:|---:|---:|---:|
| Graph Double DQN · 7103 | 88.53% | 95.06% | 9.25% | 9.94 | 6.04 |
| Dose-aware | 88.28% | 95.99% | 11.73% | 7.87 | 3.87 |
| Greedy | 66.83% | 86.78% | 19.28% | 9.35 | 9.35 |
| Random | 0.70% | 29.64% | 58.88% | 21.37 | 10.81 |

I chose seed 7103 as the demonstration before testing. Across five independently trained networks, mean completion was 84.10% on C1 and 53.35% on C2. The submitted network reached only 30.83% on C2. Performance depends on where the target lies relative to sensitive sites. A planner tailored to C1 reached 93.03%.

## Training and reward

The network scores legal combinations of silicon atom, neighboring carbon and exposure. It uses local graph features, the target and the remaining budget. Training used 8,192 hybrid AtomFab Gym transitions across 50 four-site designs and 2,048 masked Double DQN updates. The C1 evaluation seed was `7342332798894398940`.

The reward adds 1 for completion and 0.20 per unit of progress toward the target. It subtracts 1 for damage and 0.015 per exposure unit. Across four separate validation targets and five fits, adding these terms to the success-only reward reduced damage from 15.75% to 8.50%. Completion changed from 75.20% to 76.75%. All results describe simulations.

## Run the submitted model

Use Python 3.11 in a fresh environment. From the repository root, install [AtomFab Gym 0.6.3](https://github.com/glorenz1/atomfab-gym/tree/28e3492c5cb6b50b943d418387cbcced1f6af98b), extract the archive and run the verifier.

```sh
python -m pip install "atomfab-gym[physics] @ git+https://github.com/glorenz1/atomfab-gym.git@28e3492c5cb6b50b943d418387cbcced1f6af98b" numpy==2.4.6 scipy==1.17.1 gymnasium==1.4.0 ase==3.30.0
python -m zipfile -e submission/fabrication.zip submission/fabrication
python submission/fabrication/fabrication_policy.py
```

The verifier checks all paired records and replays the first five scenarios with each controller on CPU. Add `--all` for all 16,000 trajectories. The archive contains the policy and reward code, one trained checkpoint, training settings, target, evaluation plan, recorded episodes and offline viewer.

For the [notebook](submission/OBO.ipynb), install JupyterLab with `python -m pip install jupyterlab` in the same environment and run `python -m jupyter lab submission/OBO.ipynb`. Choose **Run All Cells** to replay two contrasting episodes and recalculate the comparison.

## Credits

I used Gregory Lorenz’s [AtomFab Gym and challenge starter](https://github.com/glorenz1/atomfab-gym/tree/28e3492c5cb6b50b943d418387cbcced1f6af98b/hackathon). Valency MCP supported the literature review. Codex assisted with implementation, verification, writing and production. Narration uses Software Mansion AI Labs’ [Reverb-TTS](https://huggingface.co/software-mansion/Reverb-TTS).

[MIT license](LICENSE). The site includes license notices for its libraries and fonts. Design review used Unslop by [Damir Sokolovsky](https://x.com/heydamir) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
