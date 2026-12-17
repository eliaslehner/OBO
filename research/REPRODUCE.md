# Reproducing the study

## Check the records first

Use a fresh Python 3.11 virtual environment. The [Windows dependency list](../submission/requirements.txt) pins the AtomFab Gym 0.6.3 source revision, physics extra and analysis dependencies. Run these commands from the OBO root. The environment settings apply to the current shell.

```powershell
$env:PYTHONUTF8 = '1'
$env:JAX_PLATFORMS = 'cpu'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
python -m pip install -r submission/requirements.txt
python research/audit.py
python research/replay.py
```

[Audit](audit.py) works in temporary storage. It checks hashes, restores 180 snapshots, regenerates the 50 targets and checks training buffers, probes and exclusion rules. It recounts 24,000 experiment 6 outcomes from frames, checks 429,000 experiment 7 trials and 12,000 validation rows, then compares 16,000 ZIP outcomes by seed, start and trial metrics. CPU timings are excluded. It also checks the corrected and superseded 25,600-row physical panels. Add `--write` to regenerate the seven [derived tables](tables). No simulation is required for this step.

[Live replay](replay.py) rebuilds the two Y policy tables per placement from the original fitted rates, checks table identities, then reruns the first two scenarios for all three controllers on each Y in hybrid mode. The physical checks use the first conservative seed of layout variant zero for every primary policy and voltage setting. These 56 episodes compare complete records, including ordered events and delivered seconds. The C1 challenge verifier has its own [instructions](../submission/README.md).

### Platform limits of the physical replay

The strict experiment 8 comparison uses [Windows x64 records](original/results/experiment8/freeze.json). On macOS arm64 with Python 3.11.15 and the same simulator and numerical library versions, `python research/replay.py` stops at the first dimer's seventh step. The delivered time differs by about 6 microseconds. A separate comparison of all 56 episodes at revision `59d0564` found 26 exact matches and 29 with differences confined to dwell time and electron count.

The remaining case was the dose-aware controller on the conservative chevron (variant 0, seed `67387465252458609`). On the Mac, the two highest scores differed by less than 5 × 10⁻¹¹. The controller chose action 4 and finished in eight steps (40 s). The archived run chose action 22 and finished in five (25 s). All 56 success and damage outcomes agreed. The separate C1 verifier matched all 16,000 live trajectories on this Mac.

## Rebuild reference policies and run the original tests

Use a new folder for each run. [Preparation](prepare.py) restores inputs in the paths used by the original programs. [Reference generation](references.py) uses the original solvers, compares all 30 table hashes, then checks the reloaded policies. Allow several hundred megabytes of disk space. The models were frozen before the test seeds were drawn.

```powershell
$work = Join-Path $env:TEMP ("obo-" + [guid]::NewGuid())
python research/prepare.py $work
python research/references.py $work
$env:PYTHONPATH = Join-Path $work 'atomfab/hackathon'
python -m unittest -v experiment7.policy_tests experiment7.refs_tests experiment7.analysis_tests experiment8.test_experiment8 experiment8.test_physics
python -m experiment7.fabrication_policy --workers 2
python -m experiment7.analysis
python -m experiment8.mechanism
```

The supplementary experiment 7 verifier checks four paired scenarios on ten targets across five fits and three starter baselines (320 trajectories). Its `--all` option checks all 165,000 neural trials against block digests. The analysis regenerates learning curves and the original 5,000-draw crossed bootstrap. [Experiment 8 analysis](original/atomfab/hackathon/experiment8/analysis.py) exposes `summarize(read_trials())` for the corrected 10,000-draw contrasts. The full behavior analysis additionally requires the original trajectory blocks.

## Original training commands

These are historical procedures for an independent replication. None of the checks above retrains a network. Keep the CPU settings above for JAX MD. For experiment 7 install [the CUDA requirements](requirements-gpu.txt) in a separate environment with the matching CUDA 12 runtime and a compatible NVIDIA driver. The [original trainer](original/atomfab/hackathon/experiment7/train.py) uses CuPy directly. The optional `--cuda` flag on the reference solvers accelerates planning too. Experiment 8 trains its own NumPy model.

```powershell
python -m pip install -r research/requirements-gpu.txt
$work = Join-Path $env:TEMP ("obo-new7-" + [guid]::NewGuid())
python research/prepare.py $work --fresh 7
$env:PYTHONPATH = Join-Path $work 'atomfab/hackathon'
$env:CUPY_CACHE_DIR = Join-Path $work 'atomfab/runs/experiment7/cupy'
python -m experiment7.design
python -m experiment7.references --cuda
python -m experiment7.refs_bounds --cuda
python -m experiment7.collect
python -m experiment7.train
python -m experiment7.evaluate freeze
python -m experiment7.validate
python -m experiment7.evaluate final --workers 8
python -m experiment7.audit --hybrid --workers 8
python -m experiment7.check_controls
python -m experiment7.benchmark
python -m experiment7.analysis
```

To refit only from the five recorded buffers, use a restored workspace without `--fresh` and run `python -m experiment7.repeat` there under the CUDA environment. It checks every parameter array against the historical weights. A full numerical repeat depends on hardware and library versions.

```powershell
$work = Join-Path $env:TEMP ("obo-new8-" + [guid]::NewGuid())
python research/prepare.py $work --fresh 8
$env:PYTHONPATH = Join-Path $work 'atomfab/hackathon'
python -m experiment8.mechanism
python -m experiment8.train --workers 8
python -m experiment8.run freeze
python -m experiment8.run final --workers 8
python -m experiment8.impact
python -m experiment8.analysis
python -m experiment8.verify
```

Fresh runs draw new evaluation seeds by design. Their estimates and provenance files will differ. A new experiment 7 draw uses a compact archive of the original experiment 3 rate estimates. Its input archive hash will therefore differ too.

## Provenance and scope

The original source is Elias Lehner's Microscopy-Hackathon-AtomFab research checkout at commit `94859a9b0053a4dd35016c086bdf08e520211015`. [Source files and selected records](original) retain their relative paths and original bytes, including mixed line endings. The exact [checksums](SHA256SUMS) cover this selection and the two compact archives. The [license](../LICENSE) identifies the contributors. All measurements here are synthetic or model-derived. The release scripts, written with Codex assistance, reassemble and check existing experiments.

- The package installs the simulator separately. The restored Python and JSON tree must reproduce the recorded simulator hash. The pinned ZIP uses LF for both Tersoff parameter files. The original freeze hashed their Windows CRLF bytes. Preparation restores those line endings only in the working copy and requires the exact two recorded SHA-256 values. The Windows compatibility module defers an unused UMA import and supplies file locking to an older runner. It leaves forces and transition rates unchanged.
- The [five experiment 3 models](original/results/experiment3/models/y-risk) are unchanged members of `results/experiment3/fabrication.zip` with original archive digest `7b3a5a398742ed20d784d725b15910673137013bd5489f6a070c2ea6e6892e6c`. The loader checks their individual hashes in the [original freeze](original/results/experiment3/freeze.json). Preparation builds a smaller container. The full historical experiment 6 archive verifier requires the original container. Use the recount and live checks above for this release.
- The [experiment 7 freeze](original/results/experiment7/freeze.json) maps every input path to SHA-256. [Snapshots](snapshots.zip) contain 155 distinct additional NPZ files. The five primary final models are separate, with fit 7103 stored under submission. Twenty repeated initializations are restored by digest. The [original logs](original/results/experiment7/checkpoints) preserve every fit, reward, step, loss and timing.
- The [pulse replay sample](pulses.jsonl.gz) contains original JSONL lines from the [corrected blocks](original/results/experiment8/digests.json) in `experiment8.run.jobs` order. The original correction notice is stored as `initial/notice.txt` and restored to its historical filename. Its description of the full archive refers to the source checkout.
- Experiments 1–5 and the later Y follow-up are represented by selected historical summaries and prerequisites. The full original presentations, caches, intermediate runs and large raw trajectory collections for experiments 7 and 8 remain outside this release. The trial tables, original hashes, paired C1 report and selected pulse records support the checks described above.
