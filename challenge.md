# Challenge 3.18 / Reinforcement learning for atomic fabrication

The [AtomFab brief](https://github.com/glorenz1/atomfab-gym/tree/28e3492c5cb6b50b943d418387cbcced1f6af98b/hackathon) asks for a controller that builds a chosen silicon configuration with a simulated electron beam. The scored demonstration uses the supplied hybrid environment for both collection and evaluation. The [collector](research/original/atomfab/hackathon/experiment7/collect.py) calls `env.reset` for each new episode and `env.step` for each action. Training then samples stored transitions. Controller inference uses NumPy and SciPy.

| Question | Evidence |
|---|---|
| What was fixed before evaluation? | [Target](submission/source/target.json), [evaluation plan](submission/source/evaluation-plan.json), [protocol](research/original/results/experiment7/PROTOCOL.md), [holdout roots](research/original/results/experiment7/holdout.json) |
| What did the agent learn? | [Architecture and reward](research/MODEL_CARD.md), [five fits](research/tables/transfer.csv), [validation](research/tables/validation.csv) |
| How did it compare with the baselines? | [Five metrics](evaluation/c1.csv), [paired uncertainty](research/tables/paired.csv), [win and failure](submission/OBO.ipynb) |
| How can a judge check it? | [Offline viewer and verification](submission/README.md), [source](submission/source), [limitations](research/README.md) |

The [event instructions](https://kaliningroup.github.io/mic_hackathon_3/submissions/) request one entry per team and challenge, a roughly two-minute [video](submission/AtomFab-Overview.mp4), a [one- or two-page summary](submission/AtomFab-Hackathon-Summary.pdf) and a publicly readable code snapshot with a [README](README.md). The [archive](submission/fabrication.zip) is the runnable C1 submission. Experiments on other targets and physical rates provide context. The [form](https://tally.so/r/rD64k2) also asks the team to confirm attribution, prior work, authorship and permission to share.
