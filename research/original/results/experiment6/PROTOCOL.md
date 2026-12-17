# Experiment 6 · Can a Y reach 85% completion with less than 10% damage?

Written after discrete model exploration and before drawing the hybrid
test panel. Evaluate the original Y-risk and a separate design alternative.
The targets concern exact builds and the fraction of all trials that end
in synthetic damage. Count every exhaustion as a failed build. Report
exposure, actions and site accuracy across all trials. Experiment 5's mean
exposure goal is no longer a constraint. Keep both hard episode budgets.

## What stays fixed

Use unmodified AtomFab Gym 0.6.3, the published fabrication probabilities,
the same 3 × 2 sheet, four silicon atoms, protected site 6, sensitive sites
4 and 11, displacement three, 18 commands and 32 exposure units. Use legal
masked actions until termination or exhaustion. No retries, early stopping,
filtered starts, additional probes or access to simulator randomness.

- **Original** has center 12 with arms 3, 11 and 13.
- **Centered** has center 11 with arms 10, 12 and 20. The center moves
  by one bond. This changes two target sites and the reset distribution.
  Keep the results separate. In development we explored Y placements on
  this sheet. Moving to 11 keeps the sensitive site as a required target
  and makes it more likely to start occupied.

## Controllers and feasibility

Average the five archived experiment 3 Y-risk transition estimates equally
within each focus class and dose. Recompute the full finite-horizon policy
for each design. The primary method (`risk`) scores an exact build +1,
damage −1 and either exhaustion 0. The ablation (`completion`) changes
only the damage payoff to zero. Include the classical dose-two planner.
The two learned controllers have no additional training or calibration.

Separately, give a discrete solver the true event law and integrate over
the exact Gym reset distribution. For each nonnegative damage price p,
compute the optimum V(p) of C − pD and check it by forward propagation.
At D ≤ 0.10 the success probability C is at most V(p) + 0.10p.
Also bound the original task after relaxing both budgets and allowing
abandonment. Grant every surviving unfinished path success after 100
actions. The price grid and this diagnostic are specified in bounds.py.
These calculations assume accepted swaps and bound expectations.

## Fresh evaluation

Freeze the input hashes, plans and learned action tables. Then draw one
new set of 4,000 scenarios excluding earlier panels and probes. Within each
placement, all three controllers share the same starts, slots and random
streams. Share trajectories only while all decisions agree through the end.
Keep the same seed list for the second placement, where starts can differ.
Check commands and replay the recorded trajectories. No tuning on this panel.

For each placement separately check C ≥ 85% and D < 10% on the full sample.
Report two-sided 95% Wilson intervals. Flag stronger evidence when the
lower completion limit is at least 85% and the upper damage limit is below
10%. These directional limits each use a 2.5% tail. For descriptive paired
differences within each placement resample entire scenarios 10,000 times
with seed 620570. Show site 11 occupied and empty as descriptive strata.
