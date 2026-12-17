What generalizes across silicon targets?
========================================

A frozen graph policy built the unfamiliar C1 layout in 3,541 of 4,000 simulated attempts. On C2 the same checkpoint finished only 1,233. Both drawings had four silicon atoms and the same budgets. The change in geometry also changed the available starts and which sensitive sites had to be filled.

[Model and training](MODEL_CARD.md) / [Run the checks](REPRODUCE.md) / [Valency searches](valency.md) / [Original Python modules](original/atomfab/hackathon) / [SHA-256 inventory](SHA256SUMS)

Experiment 7 / The submitted controller
---------------------------------------

The [protocol](original/results/experiment7/PROTOCOL.md) specifies the first fit, 7103, at 2,048 updates for the single-model demonstration. It also specifies reporting all five fits. Each model scored actions for every target with the same weights throughout evaluation.

| Fit | C1 exact | C1 damage | C1 exposure | C2 exact | C2 damage | C2 exposure |
|---|---:|---:|---:|---:|---:|---:|
| 7103 | 88.525% | 9.250% | 9.94 | 30.825% | 11.825% | 15.11 |
| 7207 | 77.150% | 12.100% | 14.49 | 71.750% | 28.175% | 12.34 |
| 7307 | 83.150% | 9.900% | 10.26 | 54.575% | 17.700% | 15.00 |
| 7411 | 82.925% | 8.175% | 10.11 | 50.900% | 30.225% | 19.85 |
| 7517 | 88.750% | 9.875% | 9.35 | 58.675% | 13.400% | 17.31 |
| **Five-fit mean** | **84.100%** | **9.860%** | **10.83** | **53.345%** | **20.265%** | **16.01** |
| Dose-aware | 88.275% | 11.725% | 7.87 | 65.775% | 34.225% | 8.41 |
| Per-target planner from experiment 6 | 93.025% | 6.975% | 8.18 | 75.425% | 12.600% | 15.04 |

[Every controller and fit](tables/transfer.csv) / [Target summaries and intervals](original/results/experiment7/analysis/summary.csv)

On C1, 229 pairs ended in success only for fit 7103 and 219 only for Dose-aware. In 3,312 both succeeded. The remaining 240 ended without an exact build for either. This small completion gap is compatible with sampling variation. The fitted policy caused less synthetic damage at higher mean exposure, required more actions and had lower average site accuracy.

| Fit 7103 minus Dose-aware on C1 | Difference | Paired 95% interval |
|---|---:|---:|
| Exact completion | +0.250 points | −0.800 to +1.275 |
| Synthetic damage | −2.475 points | −3.475 to −1.475 |
| Exposure | +2.076 units | +1.919 to +2.230 |
| Actions | +2.169 | +2.065 to +2.276 |
| Site accuracy | −0.925 points | −1.338 to −0.525 |

This [additional analysis](tables/paired.csv) resamples the 4,000 paired scenarios 5,000 times using the [original bootstrap code](original/atomfab/hackathon/experiment7/analysis_stats.py) with fit 7103 fixed. These pointwise intervals describe that checkpoint on C1. Repeated starts are expected. Just 200 distinct occupancies occurred.

**Transfer.** Averaging two fixed drawings per tier and five fits, exact completion was 80.14% on familiar goals with new resets, 71.91% on new placements and 68.72% on new shapes. The first to last difference was 11.42 percentage points (95% interval 7.93 to 14.87). These [intervals](original/results/experiment7/analysis/gaps.csv) resample fits jointly across tasks and paired scenario indices within each task. Across C1 and C2, Dose-aware reached 77.025% and the per-target planner 84.225%. The [full comparison](original/results/experiment7/analysis/levels.csv) includes Random, Greedy, dose-two planner, stock planner, a single fitted transition model and completion-optimal dynamic programming.

On separate three- and six-atom goals, the five-fit means were 92.44% and 89.72% over 500 scenarios each. Both avoided sensitive goal sites. Two examples cannot isolate the effect of atom count. The validation [reward comparison](tables/validation.csv) and [individual runs](tables/validation_fits.csv) are separate from the test.

Experiment 6 / Moving the Y changes the starting conditions
-----------------------------------------------------------

The original goal was 3, 11, 12, 13. Moving its center from 12 to 11 gave 10, 11, 12, 20. Both use a protected site at 6 and sensitive sites at 4 and 11. The [planner](original/atomfab/hackathon/experiment6/policy.py) pools five fitted transition laws from experiment 3 and solves a new finite-horizon table for each target. Success scores +1, terminal damage −1 and exhaustion zero.

| Placement | Distinct starts | Site 11 occupied at reset | Exact | Damage | Mean exposure |
|---|---:|---:|---:|---:|---:|
| Original Y | 82 | 1,647 / 4,000 | 78.525% | 14.05% | 14.56 |
| Shifted Y | 109 | 2,737 / 4,000 | 88.050% | 8.05% | 9.89 |

In the [hybrid sample](tables/placement.csv) the same seed series generated different starts on the two drawings. On the shifted Y this planner succeeded 93.09% of the time with site 11 already occupied and 77.12% with it empty. Summing the [exact reset probabilities](original/results/experiment6/starts.csv) for occupancies containing 11 gives 41.40% on the original Y and 69.44% on the shifted Y. These are probabilities under the generator.

The [discrete calculation](original/results/experiment6/bounds.csv) assumes that all legal exchanges pass the structural check. On the original Y at most 62.76% expected completion is possible with damage capped at 10%. For a nonnegative damage price `p`, an upper bound is the optimal expected value of `success − p × damage` plus `0.1 × p`. The quoted value uses `p = 31.07421875`. The hybrid trial percentages impose no such mean damage cap.

A separate [24,000-pair follow-up](original/results/experiment6/followup/summary.csv) tested a policy that screened individual decisions. Its completion and damage differences both had intervals spanning zero. The [decision rule](original/results/experiment6/followup/decision.json) kept the original risk policy. The later experiment 7 Y rows use fresh independent streams.

Experiment 8 / Feedback during longer pulses
---------------------------------------------

This supplementary simulator models time in seconds. There is no conversion from C1 exposure units. At 60 keV the single-silicon [fixed-focus model](original/results/experiment8/dwell_ctmc.csv) gives a 0.48% chance of multiple events during 1 second and 26.45% during 10 seconds. [Beam offset](original/results/experiment8/spillover.csv), [energy](original/results/experiment8/cross_sections.csv) and [impact simulations](original/results/experiment8/offset_scan.csv) test different aspects of the model.

**Correction.** The first evaluation used the planner's nominal prior for the learned features. The networks had used a conservative prior during training and validation. After seeing those outcomes, the study [recorded the mismatch](original/results/experiment8/initial/notice.txt), [fixed the prior](original/atomfab/hackathon/experiment8/run.py) and retained all five [validation-selected weights](original/results/experiment8/selection.json). It froze the corrected code, excluded the first draw and repeated the panel on the same layouts with 2,200 fresh seeds. [Superseded results](tables/superseded.csv) are separate. The change in the learned mean from 30.29% to 30.52% also includes new sampling noise.

The primary panel crosses two held-out layouts for each of dimer, trimer and chevron with three interaction scenarios and 100 seeds per cell. Every one of these 1,800 paired cases includes seven comparators and five learned fits. A [voltage study](original/results/experiment8/voltage.csv) adds 400 scenarios under ten settings for a total of 25,600 corrected trials.

| Controller at 60 keV | Exact | Modeled knock-on | Beam time | Decisions |
|---|---:|---:|---:|---:|
| Physical planner | 52.22% | 22.33% | 53.64 s | 43.88 |
| Dose-aware | 47.33% | 26.33% | 66.35 s | 23.50 |
| Learned, five-fit mean | 30.52% | 28.70% | 74.17 s | 30.38 |

[By layout and fit](tables/physical.csv) / [Interaction scenarios](original/results/experiment8/summary.csv) / [Paired contrasts](original/results/experiment8/contrasts.csv) / [Protocol](original/results/experiment8/PROTOCOL.md)

The planner completed 940 attempts against 852 for Dose-aware. Its gain was 4.89 percentage points (paired 95% interval 2.22 to 7.56, 10,000 resamples within fixed cells). It also changed aim and order. The comparison cannot isolate dwell duration. Imaging delays are excluded. The interaction multipliers are assumptions and a modeled knock-on does not resolve a vacancy. All results are simulations.

How the earlier experiments led here
-------------------------------------

| Study | Question and archived result |
|---|---|
| [1. Routing](original/results/final_summary.csv) | On standard Y the shaped router completed 94.33%, compared with 89.50% for fixed dose two and 94.50% for the dose-two planner. |
| [2. Occupancy](original/results/experiment2/final_summary.csv) | On Y-risk a filter kept site 11 filled in all 516 occupied-start trials. Damage fell from 32.83% to 28.92%. |
| [3. Planning](original/results/experiment3/final_summary.csv) | Planning over possible landings gave 82.65% completion on Y-risk. Of 1,721 successes starting with site 11 empty, 1,390 used an indirect final entry. |
| [4. Calibration](original/results/experiment4/summary.csv) | At the published rate the calibrated policy completed 73.50% at 9.16 units including probe costs. The nominal controller completed 73.875% at 8.96. |
| [5. Exposure](original/results/experiment5/bounds.csv) | With a mean budget of ten units the original Y-risk model bounds expected completion at 75.35% at the published rate. The [separate simulation](original/results/experiment5/summary.csv) measures realized outcomes. |

The earlier rows summarize the original studies. Their tasks, panels and policies differ. Comparing the percentages as a learning curve would conflate those changes.
