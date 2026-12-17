# From recorded actions to the claims

## C1

The [submission archive](../submission/fabrication.zip) is the original evaluation exported from experiment 7. Its [member hashes](../submission/members.json) and [rebuild instructions](../submission/README.md) identify the exact report used here. The demonstration uses the first declared combined fit. The other four fits remain part of the transfer study.

Run `python scripts/c1.py` with NumPy 2.4.6 to check the [scorecard](c1.csv), [paired counts](paired.csv) and [web data](../web/c1.json). Use `--write` only to regenerate them. The [counter](../scripts/c1.py) checks episode seeds and initial positions across controllers, reconstructs occupancies, counts damage events and sums actions and doses from frames. A correct end state requires silicon at exactly 1, 3, 5 and 9. Accuracy credits each of these sites equally. A miss consumes its dose. A damage event ends the episode. All 16,000 records enter the means.

The [paired bootstrap](../research/tables/paired.csv) uses the frozen 7103 policy on 4,000 scenarios. Each draw keeps controller outcomes for a scenario together. The 5,000 resamples capture scenario variability for this fit. They do not capture training variability. Differences are graph minus reference, in percentage points for rates. In the 3,312 joint successes the graph policy still used 1.68 more units on average. Percentages in the pitch round half up from full precision. See [the audit](../research/audit.py) for exact matching to the original experiment and [training variability](../research/tables/transfer.csv) for the other fits.

| Where a claim appears | Record to inspect |
|---|---|
| README, PDF, notebook, film and C1 demo | `report.json` inside the ZIP, [holdout seed](../research/original/results/experiment7/holdout.json), [five metrics](c1.csv) and [differences](paired.csv) |
| The two choices in the film and figures | `runs.policy[4]` and `runs.dose_aware[4]` for episode 5, index 3 for episode 4. The figures show the starting sites, first graph aim and final states. The [renderer](../scripts/figures.py) moves the periodic cut to keep every illustrated exchange inside the panel. |
| Training, rewards and C2 | [Split](../research/original/results/experiment7/split.json), [training log](../research/original/results/experiment7/checkpoints/7103.json), [validation](../research/tables/validation.csv), [target means](../research/original/results/experiment7/analysis/summary.csv) and [levels](../research/original/results/experiment7/analysis/levels.csv). The 93.03% planner is `exp6`. |
| Placement and transfer chapters | [Start probabilities](../research/original/results/experiment6/starts.csv), [bounds](../research/original/results/experiment6/bounds.csv), [outcomes](../research/tables/placement.csv) and [recorded examples](../web/replay-data.js). Y scenario 91 is a different task from C1. |
| Beam timing and energy | [Cross sections](../research/original/results/experiment8/cross_sections.csv), [spillover](../research/original/results/experiment8/spillover.csv), [dwell times](../research/original/results/experiment8/dwell_ctmc.csv), [corrected results](../research/tables/physical.csv) and [contrasts](../research/original/results/experiment8/contrasts.csv). The two-hop view preserves event order, with no measured times for individual hops. |

## Hardware check

The [original configuration](../research/original/results/experiment7/checkpoints/config.json) identifies the RTX 5080 and CuPy 14.2.0. In [train.py](../research/original/atomfab/hackathon/experiment7/train.py), feature preparation is NumPy code. CUDA performs batched masked selection, target evaluation, backpropagation and Adam updates for all six variants. A device name in a configuration alone would not demonstrate that those calculations ran there.

The [new measurement](gpu-prefix.json) used native Windows, Python 3.11.15 and the archived 8,192 transitions. It captured actual CuPy arrays inside the original `fit` function on return, synchronized the device and sampled whole-device activity with `nvidia-smi`. The input, action mask, online and target parameters, Q values and gradients all resided on device 0. The run stopped after update 128. All six file hashes matched the original step-128 log. It produced no new evaluation score. GPU utilization includes any other work on the device.

To repeat with the [GPU dependencies](../research/requirements-gpu.txt) and a compatible CUDA 12 installation, use a fresh path.

```sh
python scripts/gpu_prefix.py build/first-128
```

Hybrid describes the simulation backend. JAX reported only a CPU in the tested Windows environments. The [published verifier](../submission/source/fabrication_policy.py) uses CPU JAX MD and a NumPy/SciPy policy. [Live checks](../scripts/check_replay.py) execute that file from a newly extracted ZIP. The default sample compares all commands, events and outcomes on episodes 1–5 for all four controllers. Three wall-clock fields are excluded by the original verifier. For this release, `python fabrication_policy.py --all` also matched all 16,000 live hybrid trajectories from the original C1 archive under Python 3.11.15, NumPy 2.4.6, JAX 0.8.3, JAX MD 0.2.29 and AtomFab Gym 0.6.3. The [notebook](../submission/OBO.ipynb) replays two examples and recounts the full comparison. Kokoro inference is an independent media workflow.

## Build the illustrations and PDF

In a separate Python 3.11 environment with Chrome, install [the rendering tools](rendering.txt). Run `python scripts/figures.py` and `python scripts/summary.py` from the repository root. The PDF uses the same SVG plates, C1 data and local fonts. Rebuild the offline application in `web` with `npm ci` and `npm run build` after changing captions or data. No running server is required.

## Test the presentation

From the repository root, serve the public checkout with `python -m http.server 8000 --bind 127.0.0.1`. In a second terminal with Chrome and Playwright CLI installed, run

```sh
playwright-cli -s=obo open http://127.0.0.1:8000/web/index.html --browser=chrome
playwright-cli -s=obo run-code "$(cat tests/presentation.js)"
playwright-cli -s=obo close
```

The check follows the six slides at four sizes, tests both controllers in both episodes, checks the film and captions, and visits each supplementary study.
