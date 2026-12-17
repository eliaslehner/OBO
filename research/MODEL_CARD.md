# Model card for One Bond Over

## Intended use

The [submission model](../submission/source/combined-7103-2048.npz) is a deterministic controller for legal silicon exchanges in AtomFab Gym 0.6.3. It takes the public observation and returns a single action. Use it for simulation and comparison on the specified 24-site lattice. It has no experimental validation for microscope operation.

The [predeclared demonstration](original/results/experiment7/PROTOCOL.md) uses fit 7103 after 2,048 updates with the combined reward. SHA-256 is `7a9d1c2da8dd7107cac0923b6558e80940fa23c3060554985ce3e02fa06e6732`. The entry uses one network. Results over five fits describe training variability.

## Inputs and actions

The [edge scorer](original/atomfab/hackathon/experiment7/policy.py) reads occupancy, persistent atom slots, targets, protected sites, neighbors, remaining budgets, site rates and the legal action mask. It combines zero-, one- and two-hop neighborhood features at both endpoints with shortest-path assignment costs, geometric gains, event probabilities and dose. These hand-designed matching features supply a strong prior.

For each active slot, three directions and three doses give nine candidate actions. A 48 → 32 → 32 → 1 network with two ReLU layers shares 2,592 weights across candidates. Masked scores are excluded before the maximum. Site identifiers, random seeds and task names never enter the readout. Inference uses NumPy and SciPy on CPU.

## Training records

- [Drawings and displacements](original/atomfab/hackathon/experiment7/design.py). Enumerate four-site subsets excluding site 6 and reserve validation and test drawings. Require at least two Si–Si bonds and maximum degree two on the periodic lattice. Group candidates by sorted degree sequence and whether they intersect a sensitive site. Draw eight without replacement per group with seed 770003, then include A1 and A2 for 50 training targets. The [registered split](original/results/experiment7/split.json) assigns displacement 2 to 22 goals, 3 to ten and 4 to eighteen. The common evaluation displacement is 3.
- [Collection](original/atomfab/hackathon/experiment7/collect.py). For each of 7103, 7207, 7307, 7411 and 7517, draw a training goal on reset. Use a hybrid environment with 18 actions, 32 synthetic exposure units, protected site 6 and sensitive sites 4 and 11. Call `reset(seed=...)` and check the returned backend. Choose a uniformly random legal action with probability 0.22, Planner with 0.50 or Greedy with 0.28. For guided moves, redraw an affordable dose with probability 0.72. Check legality and record the actual `step` result.
- [Buffers](original/results/experiment7/buffers). Each fit stores 8,192 transitions. Independent random streams control goal choice, actions and reset seeds. Every variant within a fit shares that buffer, starting weights and minibatch indices. The goal stays fixed across transitions. A nonterminal final transition retains its observed next state. No target relabeling or policy learning occurs during evaluation.
- [Masked Double DQN](original/atomfab/hackathon/experiment7/train.py). Uniform replay with replacement, batch 256. Select the legal next action with the online weights. Score it with the delayed weights, clip continuation to [−1.5, 2], multiply by 0.97 and add the reward. Terminal transitions have no continuation. Adam uses β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸. Learning rate is 0.002 through update 1,536 and 0.0007 thereafter. Copy weights to the target every 64 updates.
- [Recorded configuration](original/results/experiment7/checkpoints/config.json) and [losses, probes and timing](original/results/experiment7/training.csv). CuPy 14.2.0 on the RTX 5080 optimized six independent parameter sets together per fit. Feature preparation, hybrid interaction and scoring were separate CPU steps. The simulator backend describes the physics. Checkpoints at 0, 128, 512, 1,024, 1,536 and 2,048 updates yield 180 records.

## Reward comparison

Every variant scores +1 for success. The distance term rewards a reduction of one assignment hop by +0.20. The trainer negates Gym's after-minus-before delta. Damage costs one and each delivered exposure unit costs 0.015. The blind control also removes goal-derived matching features.

| Reward on validation | Exact | Damage | Exposure | Actions | Site accuracy |
|---|---:|---:|---:|---:|---:|
| Success alone | 75.20% | 15.75% | 14.13 | 7.97 | 89.56% |
| Add distance | 76.65% | 16.65% | 14.28 | 7.86 | 92.75% |
| Add damage | 63.60% | 8.60% | 15.24 | 10.01 | 77.71% |
| Add exposure | 80.75% | 13.75% | 10.44 | 5.78 | 91.88% |
| All three | 76.75% | 8.50% | 12.54 | 7.67 | 90.56% |
| All three, goal hidden | 3.90% | 18.38% | 29.14 | 15.36 | 44.82% |

[Validation trials](original/results/experiment7/validation.csv.gz) / [Exact estimates](tables/validation.csv) / [Per fit and goal](tables/validation_fits.csv)

The exposure-only addition had the highest validation completion. The combined reward reduced damage. The original protocol fixed the combined variant and final checkpoint before evaluation. Each row represents five fits on four validation plans with 100 paired scenarios per plan. Three blind trials failed structural checks.

## Separation and limitations

[Validation](original/atomfab/hackathon/experiment7/validate.py) reuses the first training reset per drawing only for training probes. Validation roots 7719001 through 7719004 generate separate streams. The first five cases per validation plan also serve as learning probes. The [freeze](original/results/experiment7/freeze.json) preceded the [test draw](original/results/experiment7/holdout.json). The [evaluator](original/atomfab/hackathon/experiment7/evaluate.py) checks for reused seeds, pairs starts and random streams within target and runs Random separately with episode-index seeds. Deterministic paths may share a record only when every action matches until termination.

A1 and A2 recur as goals. A sublattice parity change excludes their evaluation starts from training resets. Intermediate occupancies can recur. The [coverage audit](original/results/experiment7/analysis/coverage.csv) found 4,808 same-goal overlaps in 40,000 fit-scenario pairs ignoring budgets. B1 and B2 reuse shapes at new placements. C1 and C2 have zero and one Si–Si bond respectively, ruling out symmetry-equivalent training or validation goals. Both Y targets have a degree-three center.

[Results and uncertainty](README.md) include all failed builds in exact completion. Other metrics average over valid trials, including damage and exhaustion. One experiment 6 comparator trial on A2 was invalid. Site accuracy gives partial credit for occupied target sites. Risk, geometry and reset difficulty vary together. Synthetic exposure does not measure physical time. The separate physical-rate networks use different features, rewards, selection rules and units.
