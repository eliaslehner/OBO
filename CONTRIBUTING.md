# Contributing to One Bond Over

Use a branch and describe one change per Conventional Commit. Include the input revision and command for a new result. Keep new trials in a fresh directory. Published seeds, checkpoints, action traces and the superseded pulse comparison are evidence for the original study.

Run `python -m unittest discover -s tests -v` with NumPy 2.4.6 and SciPy 1.17.1. Check the [ZIP build](submission/README.md) before changing any submission code. Changes to the simulator, policy, masking or seed generation also need the live comparison and notebook check. Report the first divergent event with controller, fit, episode and seed.

For web changes, run `npm ci` and `npm run build` in `web`. Test `index.html` from disk, including the controller switch in both C1 episodes, English captions and the files menu on a small screen. Keep the claim-to-data links in the [evidence guide](evaluation/README.md) current.
