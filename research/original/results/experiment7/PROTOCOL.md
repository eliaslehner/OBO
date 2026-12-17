# Experiment 7 · A shared graph policy for unseen targets

Design recorded locally before collecting the learning buffers. The outcome of
interest is exact completion on a previously unseen target geometry without
any parameter update. Success alone does not establish a practical advantage.

## Sampling and separation

Use AtomFab Gym 0.6.3, the unchanged fabrication rates and hybrid JAX MD in
every training interaction, probe, evaluation and simulator replay. All ten
test plans and all four validation plans use 3 × 2 cells, protected carbon 6,
sensitive 4 and 11, displacement 3, 18 actions, 32 exposure units and six
slots (mask unused slots). No manual starts, filtering, retries or stopping
after a success quota. No future information, target relabeling or policy
access to seeds. See split.json and plans/ for the declarations.

- A1/A2 are two of 50 training targets. Training uses displacement two
  on these two. On the bipartite graphene graph every exchange flips
  the parity of the number of silicon atoms on one sublattice. All
  training and validation resets have even parity, all A test resets
  odd. This excludes every A start, even across training goals. Intermediate
  occupancies may recur. This test includes a change of starting distance.
- B1/B2 move the respective known paths (end-to-end squared distances
  seven and four in bond units) to previously unused placements.
- C1/C2 have zero and one Si–Si bond respectively. Every training and
  validation target has at least two bonds and no degree-three center.
  Thus no lattice symmetry, including translations, rotations or reflections,
  maps a training or validation drawing to C or either reserved Y.
  The two Y tasks from experiment 6 are separate historical comparisons.
- Include a trimer and a six-site ring as exploratory transfers with the
  same settings. Their size is absent throughout fitting and validation.
  Four validation placements have a bent trimer and an isolated site.

## Fits and controls

For each of 7103, 7207, 7307, 7411 and 7517 collect 8,192 hybrid commands
with a mixture of uniform legal exploration, Greedy and stock Planner
spatial moves at varying doses. Keep the final transition even when
collection ends mid-episode. Sample the same off-policy data for each
reward and the goal ablation within fit. No demonstrations from a DP table.
Train a graph convolutional edge scorer with shared parameters using masked
Double DQN. Replay the original transitions without HER. The only deployment
input is the public observation. Use matching geometry computed from it,
budget, occupancies, local neighborhoods, masks and site probabilities.
The blind fit removes the target and all features derived from it.
It retains the original training reward.

All rewards include +1 on exact success. The distance term adds 0.20
times the realized reduction in matching distance, damage costs 1 and
exposure costs 0.015 per delivered unit. Compare success alone, each
addition separately, all together and the blind combined control.
Keep **combined** as primary for every target and seed. Report the final
checkpoint after 2,048 updates, with no validation or test winner selection.
Assess learning with fixed training and validation probes, and ablations
on the four validation plans (100 scenarios each). First seed 7103 is
the fixed single-model demonstration, never an ensemble.

## Independent tests

Hash training code, models, reference identities, simulator and protocol
before drawing fresh independent evaluation streams for the ten targets.
Use 4,000 scenarios per primary target, 500 per size transfer. Reproduce
Gym's SeedSequence spawning, per-index baseline randomization and _episode
metrics. Each controller receives the same reset and per-step random stream
within scenario. Share exact paths only when every command agrees to the
end. Retain all failures including unstable outcomes. Compare the five
replicates with Random, Greedy, dose-aware, planner at dose two, stock
planner, experiment 3 (archived first Y-risk fit 401), experiment 6 (pooled
five fits, unit damage price) and discrete completion-optimal DP. Only
references may solve target-specific tables. Check model feasibility from
reset mass, nonnegative prices on damage and exposure, and feasible policies.
The discrete model assumes accepted legal exchanges and bounds expectations.

Report exact completion over all trials, valid-trial damage, exposure,
accuracy and actions, plus paired costs on joint successes. Goals are
completion ≥85%, damage <10%, exposure ≤10 simultaneously per target.
Use 5,000 percentile bootstrap draws (seed 720570). Resample training
replicates jointly across targets and variants and scenario blocks within
target across controllers. Weight the two fixed targets in each tier
equally. Do not extrapolate uncertainty to a population of unseen geometries.
Compare A, B and C both directly and relative to their own DP references.
Keep both Y placements and both size transfers separate. Report descriptive
paired 95% intervals, no multiplicity-adjusted discovery claims. A positive
practical finding requires higher completion than experiment 6 on the
same task with no increase in damage or exposure. Report costs and failures
even if any of these objectives cannot be met.
