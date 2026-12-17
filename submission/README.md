One Bond Over / Challenge 3.18
==============================

[Watch the film (1:49)](AtomFab-Overview.mp4) / [English captions](AtomFab-Overview.srt) / [Two-page summary](AtomFab-Hackathon-Summary.pdf) / [Notebook](OBO.ipynb) / [Agent and replays](fabrication.zip) / [Presentation](../web/index.html)

Replay the C1 submission
------------------------

Extract [fabrication.zip](fabrication.zip) and open `report.html` offline. Select **policy** in episode 5 and step through aims 22, 1 and 5. Switch to **dose_aware** to see a damage event on its second shot. In episode 4 the baseline succeeds and the network fails. The viewer reads every trajectory from the archive.

Recompute and replay
--------------------

Use a fresh Python 3.11 virtual environment. From the repository root on Windows with [uv](https://github.com/astral-sh/uv), run

```powershell
uv venv --python 3.11.15 .venv
uv pip install --python .venv/Scripts/python.exe -r submission/requirements.txt
.venv/Scripts/python.exe scripts/check_replay.py --live --notebook
```

[requirements.txt](requirements.txt) pins the Windows x64 environment, including [AtomFab Gym 0.6.3](https://github.com/glorenz1/atomfab-gym/tree/28e3492c5cb6b50b943d418387cbcced1f6af98b) with the physics extra. The command above uses the CPU for NumPy, SciPy and JAX MD. The hybrid setting specifies how the simulator validates proposed swaps. Exposure is a synthetic budget and has no conversion to seconds.

- `--live` verifies the archive, extracts it into a temporary directory and runs [fabrication_policy.py](source/fabrication_policy.py) unchanged. It checks all four sets of 4,000 records, including the paired starts, episode seeds and summaries. It then repeats the first five scenarios with all four controllers. The comparison excludes three wall-clock measurements and requires equality everywhere else.
- `--notebook` runs every code cell in [OBO.ipynb](OBO.ipynb) in a fresh kernel and checks its printed output. The notebook repeats episodes 5 and 4 for all four controllers, shows two of them and recomputes the C1 table from all 16,000 archived runs. No training occurs.
- For the direct challenge check, run `python fabrication_policy.py` from the extracted directory with the same environment active. Add `--all` for a much longer live replay of all 16,000 runs. The standard check replays 20.

What was frozen
---------------

The [training record](source/training.json) identifies the [graph network](source/policy.py) for fit 7103 after 2,048 updates. Its `settings.displacement` of three applies to the [C1 evaluation](source/evaluation-plan.json). The [50 training targets](../research/original/atomfab/hackathon/experiment7/design.py) used displacements of two, three or four. The evaluation root is `7342332798894398940`. NumPy SeedSequence generates one 64-bit seed per scenario. The baseline policy seed is the zero-based episode index. The viewer numbers episodes from one.

[Research results](../research/README.md) include all five fits, reward comparisons and transfer studies. The demonstration archive contains one checkpoint and one target.

Rebuild without training
------------------------

Use Python 3.11.15 with zlib 1.3.1 for byte-for-byte reconstruction. Run these commands from the repository root with the environment active.

```sh
python scripts/build_zip.py --check
python scripts/build_zip.py
```

The first command compares the build in memory. The second writes the verified archive. Both use the standard library only. The [builder](../scripts/build_zip.py) fixes the member order, timestamps, permissions and compression settings. It checks the [nine SHA-256 digests](members.json) and the original archive hash before writing.

The [source directory](source) contains the original member files from [OBO revision 4c79ead](https://github.com/eliaslehner/OBO/tree/4c79eadceab701469702e538ef66aba13df48bbf/submission), with the following storage changes.

- [report.json.gz](source/report.json.gz) decompresses to the original 48,838,742-byte report.
- The [AtomFab viewer template](source/viewer.html), [cell geometry](source/geometry.json) and report regenerate `report.html`. The template comes from the pinned Gym commit under the [MIT license](source/LICENSE). The projection comes from the original viewer. The build stores 64-bit seeds as decimal strings in the browser to preserve every digit.

Original and rebuilt archive SHA-256

```text
93056a60dc1389a8dcdb4cd6e48729672ff04f4641722009224698c71dad263f
```
