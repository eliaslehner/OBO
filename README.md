![OBO, One Bond Over. Microscopy Hackathon 3, challenge 3.18.](assets/obo.svg)

**Can a graph policy place four silicon atoms on a target it never saw in training?** In simulated graphene, the agent completed **3,541 of 4,000** builds on C1. The dose-aware baseline completed 3,531. The agent damaged 99 fewer sheets, but used 2.08 more synthetic exposure units per attempt.

[Watch the film (2:00)](submission/AtomFab-Overview.mp4) / [English captions](submission/AtomFab-Overview.srt) / [Two-page PDF](submission/AtomFab-Hackathon-Summary.pdf) / [Notebook](submission/OBO.ipynb) / [Submission ZIP](submission/fabrication.zip) / [Offline demo](web/index.html)

<picture>
  <source media="(max-width: 580px)" srcset="assets/episode-5-mobile.svg">
  <img src="assets/episode-5.svg" width="100%" alt="Episode 5 starts with silicon at 2, 3, 9 and 21. The graph policy aims at 22 first and fills all four rings. Dose-aware ends with three rings filled and a damaged sheet.">
</picture>

**Episode 5.** The policy aims at site 22 even though it lies outside the target. That move puts silicon one bond from site 5. The next two shots move silicon from 2 to 1 and from 22 to 5. Dose-aware fills site 1 first. Its second shot at 22 damages the sheet.

**[Episode 4 reverses the outcome.](assets/episode-4.svg)** The first shot aims at 1 but lands at 19. Later the policy tries site 3 four times in a row. The first three attempts miss and the fourth damages the sheet. Dose-aware finishes in three.

What changed across 4,000 paired attempts?
-------------------------------------------

C1 requires sites **1, 3, 5 and 9** on a periodic 3 × 2 sheet. All four controllers faced the same 200 distinct starts and seed sequence. Each start was three exchanges from the goal. The budget was 18 shots and 32 exposure units.

| Controller | Exact builds | Accuracy | Damage | Exposure | Shots |
|:---|---:|---:|---:|---:|---:|
| Graph Double DQN, 7103 | 3,541 (88.53%) | 95.06% | 370 (9.25%) | 9.94 | 6.04 |
| Dose-aware | 3,531 (88.28%) | 95.99% | 469 (11.73%) | 7.87 | 3.87 |
| Greedy | 2,673 (66.83%) | 86.78% | 771 (19.28%) | 9.35 | 9.35 |
| Random | 28 (0.70%) | 29.64% | 2,355 (58.88%) | 21.37 | 10.81 |

Accuracy measures the share of target sites filled at the end. Exact completion requires all four. Exposure and shots are means over all attempts, including failures. [Recount all 16,000 runs](scripts/c1.py) or inspect the [unrounded results](evaluation/c1.csv).

The graph policy alone succeeded 229 times and dose-aware alone succeeded 219 times. The 95% paired bootstrap interval for the completion difference spans **−0.80 to +1.28 percentage points**. The evidence for lower damage is stronger, with an interval of **−3.48 to −1.48 points**. Dose-aware used fewer shots and achieved higher mean accuracy. [Paired comparisons](research/tables/paired.csv)

How the policy learned
----------------------

The [trainer](research/original/atomfab/hackathon/experiment7/train.py) uses 8,192 hybrid AtomFab Gym transitions per fit across 50 four-site designs. Over 2,048 masked Double DQN updates, the network learns to score legal combinations of atom, neighboring carbon and exposure. The reward adds 1 for completion and 0.20 per unit of progress. Damage costs 1 and each exposure unit costs 0.015.

On four validation targets across five fits, adding progress and costs to the success-only reward changed damage from 15.75% to 8.50% and completion from 75.20% to 76.75%. [Reward comparison](research/tables/validation.csv)

**One fit does not describe transfer.** The predeclared demonstration fit, 7103, completed only 30.83% on C2. Across five fits, completion averaged 84.10% on C1 and 53.35% on C2. A planner tailored to C1 reached 93.03%. The [eight studies](research/README.md) include a shifted Y and a corrected physical pulse experiment. Only the latter reports beam time in seconds. All results are simulations.

Try the replay
--------------

1. Download this revision and open [web/index.html](web/index.html) locally in Chrome or Edge. Choose **Replay C1** and switch controllers. Follow the arrows through six slides. Open **Project files** for the supplementary studies. For all 4,000 scenarios, extract [fabrication.zip](submission/fabrication.zip) and open `report.html`.
2. In a fresh Python 3.11 environment, follow the [installation notes](submission/README.md). From the repository root, run the commands below to check the package, recount the data and run the live hybrid sample and notebook.

```sh
python -m pip install -r submission/requirements.txt
python scripts/build_zip.py --check
python scripts/c1.py
python scripts/check_replay.py --live --notebook
```

[Policy source](submission/source/policy.py) / [Evidence guide](evaluation/README.md) / [Model card](research/MODEL_CARD.md) / [Reproduction](research/REPRODUCE.md) / [Challenge](challenge.md)

Elias Lehner, TU Wien. Built with Gregory Lorenz’s AtomFab Gym. [Valency MCP](research/valency.md) supported the literature search. Codex assisted with implementation, analysis, verification, writing and production. Elias Lehner supplied the English voice track. [MIT license](LICENSE) / [Credits and prior work](THIRD_PARTY_NOTICES.md)
