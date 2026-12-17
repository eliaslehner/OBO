"""Submission export, custom model LOADERS, verification, and archive packaging.

Builds self-contained export directories and ``fabrication.zip`` for AtomFab
Challenge 3.18 (targets ``y`` and ``y-risk`` across seeds 101, 211, 307).

Every export directory contains:
- ``target.json``
- ``evaluation-plan.json``
- ``report.json`` and offline ``report.html``
- ``training.json`` (provenance, reward specs, checkpoint SHA-256 manifest)
- saved checkpoint JSON files for all learned policies in the report
- standalone ``fabrication_policy.py`` that reloads every checkpoint and verifies
  episode seeds and action frames on ``backend="hybrid"`` using only the
  extracted archive and installed dependencies.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence
import zipfile

from atomfab_gym import legal_actions
from atomfab_gym.agents.reference import BASELINES
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate, export_report

from y_lab.contract import (
    MODEL_REGISTRY,
    Y_LAB_DIR,
    assert_legal_action,
    build_design,
    build_settings,
    collect_provenance,
    fixed_two,
    load_agent,
    load_config,
    make_comparator,
    make_evaluation_plan,
    planner_two,
    resolve_agent_class,
    sha256_file,
    software_versions,
    write_json_atomic,
)
from y_lab.rewards import all_reward_specs


# Canonical mapping from model family -> (module_path, class_name, default_checkpoint_suffix)
LOADERS: dict[str, tuple[str, str, str]] = {
    name: (spec.module, spec.class_name, f"{name}-checkpoint.json")
    for name, spec in MODEL_REGISTRY.items()
}

COMPARATOR_REGISTRY: dict[str, Callable[[Mapping[str, Any]], int]] = {
    "fixed_two": fixed_two,
    "planner_two": planner_two,
}


@dataclass(frozen=True)
class CheckpointEntry:
    """One learned policy included in an export directory."""

    policy_key: str
    model: str
    reward: str
    source_path: Path
    archive_filename: str | None = None

    def resolved_filename(self) -> str:
        if self.archive_filename:
            return self.archive_filename
        safe_key = self.policy_key.replace("/", "__").replace(":", "__").replace(" ", "_")
        return f"{safe_key}.json"


@dataclass(frozen=True)
class FitBundleSpec:
    """Inputs needed to package one (target, seed) evaluation directory."""

    target_key: str
    seed: int
    report: dict[str, Any]
    checkpoints: Sequence[CheckpointEntry]
    subdir: str = ""  # "" for archive root (preselected main example: y, seed 101)
    primary_key: str = "policy"
    training_extra: Mapping[str, Any] | None = None


class CheckedPolicy:
    """Deterministic policy wrapper enforcing legal actions while preserving reset()."""

    def __init__(self, agent: Callable[[Mapping[str, Any]], int]):
        self.agent = agent

    def reset(self) -> None:
        reset_fn = getattr(self.agent, "reset", None)
        if callable(reset_fn):
            reset_fn()

    def __call__(self, observation: Mapping[str, Any]) -> int:
        action = self.agent(observation)
        return assert_legal_action(observation, action)


def policy(observation: Mapping[str, Any], agent: Callable[[Mapping[str, Any]], int]) -> int:
    """Validate and return a legal action from an agent (starter.ipynb-compatible)."""
    action = agent(observation)
    if action not in legal_actions(observation):
        raise ValueError("Select a joint command from the current action mask.")
    return int(action)


def load_policy_checkpoint(model_name: str, checkpoint_path: str | Path) -> Any:
    """Load a checkpoint for any registered custom model or ExposureAgent."""
    if model_name not in LOADERS:
        raise KeyError(f"Unknown model {model_name!r}; expected one of {tuple(LOADERS)}")
    return load_agent(model_name, Path(checkpoint_path))


def evaluation_policies(
    loaded_models: Mapping[str, Any],
    *,
    primary_key: str = "policy",
    comparator_names: Sequence[str] = (),
) -> tuple[Callable[[Mapping[str, Any]], int], dict[str, Callable[[Mapping[str, Any]], int]]]:
    """Build (primary, comparators) callables matching atomfab_gym.evaluation.policy.evaluate."""
    if primary_key not in loaded_models:
        raise KeyError(f"Missing primary policy key {primary_key!r} in loaded_models={tuple(loaded_models)}")
    primary = CheckedPolicy(loaded_models[primary_key])
    comparators: dict[str, Callable[[Mapping[str, Any]], int]] = {}
    for key, agent in loaded_models.items():
        if key == primary_key:
            continue
        comparators[key] = CheckedPolicy(agent)
    for comp_name in comparator_names:
        if comp_name not in comparators:
            comparators[comp_name] = CheckedPolicy(make_comparator(comp_name))
    return primary, comparators


def verify_export_dir(
    directory: str | Path,
    *,
    verify_baselines: bool = True,
    check_hashes: bool = True,
) -> dict[str, Any]:
    """Reload checkpoints from an export directory and verify hybrid replay reproduction."""
    root = Path(directory).resolve()
    required = ("report.json", "report.html", "evaluation-plan.json", "target.json", "training.json")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Export directory {root} missing required files: {missing}")

    saved = json.loads((root / "report.json").read_text(encoding="utf-8"))
    training = json.loads((root / "training.json").read_text(encoding="utf-8"))
    declaration = EvaluationPlan.load(root / "evaluation-plan.json")

    if declaration.backend != "hybrid":
        raise ValueError(f"Expected backend='hybrid', got {declaration.backend!r}")
    saved_backend = saved.get("training", {}).get("backend", training.get("backend"))
    if saved_backend != "hybrid":
        raise ValueError(f"Saved training backend must be 'hybrid', got {saved_backend!r}")
    if declaration.digest != saved["declaration_sha256"]:
        raise AssertionError(
            f"EvaluationPlan digest mismatch: {declaration.digest} != {saved['declaration_sha256']}"
        )

    loaders_manifest = training.get("loaders", {})
    if not loaders_manifest:
        raise ValueError("training.json contains an empty 'loaders' manifest")

    loaded: dict[str, Any] = {}
    verified_hashes: dict[str, str] = {}
    for policy_key, entry in loaders_manifest.items():
        ckpt_path = root / entry["file"]
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint {ckpt_path} for policy {policy_key!r}")
        actual_sha = sha256_file(ckpt_path)
        expected_sha = entry.get("sha256")
        if check_hashes and expected_sha and actual_sha != expected_sha:
            raise AssertionError(
                f"Checkpoint SHA-256 mismatch for {policy_key!r}: {actual_sha} != {expected_sha}"
            )
        verified_hashes[policy_key] = actual_sha
        loaded[policy_key] = load_policy_checkpoint(entry["model"], ckpt_path)

    primary_key = training.get("primary_key", "policy")
    comparator_names = [
        name for name in training.get("comparators", [])
        if name in saved["runs"] and name not in loaded
    ]
    baseline_names = (
        tuple(name for name in training.get("baselines", []) if name in saved["runs"] and name in BASELINES)
        if verify_baselines
        else ()
    )

    primary, comparators = evaluation_policies(
        loaded,
        primary_key=primary_key,
        comparator_names=comparator_names,
    )
    replay = evaluate(
        declaration,
        primary,
        comparators=comparators,
        baselines=baseline_names,
        seed=saved["evaluation_seed"],
    )

    expected_keys = set(saved["runs"].keys()) if verify_baselines else (set(loaded) | set(comparator_names))
    actual_keys = set(replay["runs"].keys())
    if actual_keys != expected_keys:
        raise AssertionError(f"Replayed policy keys {sorted(actual_keys)} != expected {sorted(expected_keys)}")

    total_trajectories = 0
    for name, episodes in replay["runs"].items():
        saved_episodes = saved["runs"][name]
        if len(episodes) != len(saved_episodes):
            raise AssertionError(
                f"Policy {name!r} episode count mismatch: {len(episodes)} != {len(saved_episodes)}"
            )
        for idx, (actual, expected) in enumerate(zip(episodes, saved_episodes, strict=True)):
            if actual["metrics"]["invalid_actions"] != 0:
                raise AssertionError(f"Policy {name!r} episode {idx} took an illegal action during replay")
            if actual["metrics"]["protected_violations"] != 0:
                raise AssertionError(f"Policy {name!r} episode {idx} violated a protected site during replay")
            if actual["metrics"]["termination"] == "policy_error":
                raise AssertionError(f"Policy {name!r} episode {idx} raised a policy_error during replay")
            if actual["metrics"]["valid"] != expected["metrics"]["valid"]:
                raise AssertionError(
                    f"Policy {name!r} episode {idx} validity mismatch: "
                    f"{actual['metrics']['valid']} != {expected['metrics']['valid']}"
                )
            if actual["episode_seed"] != expected["episode_seed"]:
                raise AssertionError(
                    f"Policy {name!r} episode {idx} seed mismatch: "
                    f"{actual['episode_seed']} != {expected['episode_seed']}"
                )
            if actual["frames"] != expected["frames"]:
                raise AssertionError(f"Policy {name!r} episode {idx} frame trajectory mismatch")
            total_trajectories += 1

    return {
        "directory": str(root),
        "declaration_sha256": declaration.digest,
        "evaluation_seed": saved["evaluation_seed"],
        "episodes_per_policy": declaration.episodes,
        "verified_policies": sorted(replay["runs"].keys()),
        "verified_trajectories": total_trajectories,
        "checkpoint_hashes": verified_hashes,
        "status": "verified",
    }


def render_fabrication_policy_source(
    loaders_manifest: Mapping[str, Mapping[str, Any]],
    *,
    primary_key: str = "policy",
) -> str:
    """Generate standalone ``fabrication_policy.py`` source for an export directory.

    The generated script locates the bundled ``y_lab/`` package relative to
    ``HERE`` (searching ``HERE`` and parent directories inside the extracted
    archive), loads every checkpoint using its registered class, and verifies
    all saved policies' episode seeds and action frames on ``backend="hybrid"``.
    """
    loader_entries = "\n".join(
        f"    {policy_key!r}: (resolve_agent_class({str(entry['model'])!r}), {str(entry['file'])!r}),"
        for policy_key, entry in loaders_manifest.items()
    )

    return f'''"""Standalone verification and policy loader for AtomFab Challenge 3.18."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for _candidate in (HERE, *HERE.parents):
    if (_candidate / "y_lab").is_dir():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

from atomfab_gym import legal_actions
from atomfab_gym.agents.reference import BASELINES
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate

from y_lab.contract import make_comparator, resolve_agent_class

config = json.loads((HERE / "training.json").read_text(encoding="utf-8"))
PRIMARY_KEY = config.get("primary_key", {primary_key!r})

LOADERS = {{
{loader_entries}
}}


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class _CheckedPolicy:
    def __init__(self, agent):
        self.agent = agent

    def reset(self):
        reset_fn = getattr(self.agent, "reset", None)
        if callable(reset_fn):
            reset_fn()

    def __call__(self, observation):
        action = self.agent(observation)
        if action not in legal_actions(observation):
            raise ValueError("Select a joint command from the current action mask.")
        return int(action)


def policy(observation, agent=None):
    if agent is None:
        agent = learned
    action = agent(observation)
    if action not in legal_actions(observation):
        raise ValueError("Select a joint command from the current action mask.")
    return int(action)


def evaluation_policies(models, comparator_names=()):
    primary = _CheckedPolicy(models[PRIMARY_KEY])
    comparisons = {{
        name: _CheckedPolicy(agent)
        for name, agent in models.items()
        if name != PRIMARY_KEY
    }}
    for comp_name in comparator_names:
        if comp_name not in comparisons:
            comparisons[comp_name] = _CheckedPolicy(make_comparator(comp_name))
    return primary, comparisons


def verify(directory=HERE):
    directory = Path(directory).resolve()
    saved = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    training = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    declaration = EvaluationPlan.load(directory / "evaluation-plan.json")
    if declaration.backend != "hybrid":
        raise ValueError("Hackathon training and evaluation require hybrid JAX MD")
    saved_backend = saved.get("training", {{}}).get("backend", training.get("backend"))
    if saved_backend != "hybrid":
        raise ValueError("Saved training backend must be hybrid JAX MD")
    if declaration.digest != saved["declaration_sha256"]:
        raise AssertionError("EvaluationPlan digest mismatch")

    for key, meta in training.get("loaders", {{}}).items():
        expected_sha = meta.get("sha256")
        if expected_sha:
            actual_sha = _sha256_file(directory / meta["file"])
            if actual_sha != expected_sha:
                raise AssertionError(f"Checkpoint hash mismatch for {{key!r}}")

    comparator_names = [
        name for name in training.get("comparators", [])
        if name in saved["runs"] and name not in loaded
    ]
    baseline_names = tuple(
        name for name in training.get("baselines", [])
        if name in saved["runs"] and name in BASELINES
    )
    primary, comparisons = evaluation_policies(loaded, comparator_names=comparator_names)
    replay = evaluate(
        declaration,
        primary,
        comparators=comparisons,
        baselines=baseline_names,
        seed=saved["evaluation_seed"],
    )
    if set(replay["runs"].keys()) != set(saved["runs"].keys()):
        raise AssertionError(
            f"Policy set mismatch: {{sorted(replay['runs'])}} != {{sorted(saved['runs'])}}"
        )
    for name, episodes in replay["runs"].items():
        for idx, (actual, expected) in enumerate(zip(episodes, saved["runs"][name], strict=True)):
            assert actual["metrics"]["invalid_actions"] == 0, f"Illegal action in {{name}}[{{idx}}]"
            assert actual["metrics"]["protected_violations"] == 0, f"Protected violation in {{name}}[{{idx}}]"
            assert actual["metrics"]["termination"] != "policy_error", f"Policy error in {{name}}[{{idx}}]"
            assert actual["metrics"]["valid"] == expected["metrics"]["valid"], f"Validity mismatch in {{name}}[{{idx}}]"
            assert actual["episode_seed"] == expected["episode_seed"], f"Seed mismatch in {{name}}[{{idx}}]"
            assert actual["frames"] == expected["frames"], f"Frame mismatch in {{name}}[{{idx}}]"
    total = len(replay["runs"]) * declaration.episodes
    print(f"Verified {{total}} trajectories across {{len(replay['runs'])}} policies in {{directory.name}}")


loaded = {{
    name: cls.load(HERE / filename)
    for name, (cls, filename) in LOADERS.items()
}}
learned = loaded[PRIMARY_KEY]

if __name__ == "__main__":
    verify(HERE)
'''


def parse_run_key(
    run_key: str,
    *,
    aliases: Mapping[str, str] | None = None,
    default_model: str | None = None,
) -> tuple[str, str] | None:
    """Resolve a report ``runs`` key into ``(model, reward)``, or ``None`` for non-learned controls.

    Handles both canonical ``evaluate_target_seed_bundle`` keys (``"policy"`` with
    ``policy_aliases={"policy": "dose_q/shaped"}``, ``"dose_q/sparse"``, ``"exposure/shaped"``)
    and legacy short keys (``"sparse"``, ``"damage8"``, ``"exposure"``).
    """
    if run_key in BASELINES or run_key in COMPARATOR_REGISTRY:
        return None
    canonical = str(aliases.get(run_key, run_key)) if aliases else str(run_key)
    if canonical in BASELINES or canonical in COMPARATOR_REGISTRY:
        return None
    if "/" in canonical:
        model_name, reward_name = canonical.split("/", 1)
        return model_name.strip(), reward_name.strip()
    if ":" in canonical:
        model_name, reward_name = canonical.split(":", 1)
        return model_name.strip(), reward_name.strip()
    if canonical == "exposure":
        return "exposure", "shaped"
    if canonical in ("shaped", "sparse", "damage8"):
        if not default_model:
            raise ValueError(f"Short reward key {run_key!r} requires default_model to resolve its model family")
        return default_model, canonical
    if canonical in MODEL_REGISTRY:
        return canonical, "shaped"
    raise KeyError(
        f"Cannot resolve learned policy key {run_key!r} (canonical={canonical!r}) into a registered model/reward"
    )


def build_fit_spec_from_report(
    target_key: str,
    seed: int,
    report: Mapping[str, Any],
    train_root: str | Path,
    *,
    subdir: str = "",
    default_model: str | None = None,
    checkpoint_paths: Mapping[str, str | Path] | None = None,
    training_extra: Mapping[str, Any] | None = None,
) -> FitBundleSpec:
    """Construct a ``FitBundleSpec`` matching every learned policy key in ``report['runs']``.

    Resolves ``policy_aliases`` / ``primary_policy_name`` from ``evaluate_target_seed_bundle``
    as well as short keys so ``fabrication_policy.py`` always reproduces the exact policy set.
    """
    aliases: dict[str, str] = {}
    if isinstance(report.get("policy_aliases"), Mapping):
        aliases.update({str(k): str(v) for k, v in report["policy_aliases"].items()})
    primary_alias = (
        aliases.get("policy")
        or report.get("primary_policy_name")
        or (report.get("training", {}).get("primary_policy_name") if isinstance(report.get("training"), Mapping) else None)
    )
    if primary_alias and "policy" in report.get("runs", {}):
        aliases["policy"] = str(primary_alias)

    # Infer default_model from primary alias if not supplied
    inferred_model = default_model
    if inferred_model is None and "policy" in aliases and "/" in aliases["policy"]:
        inferred_model = aliases["policy"].split("/", 1)[0].strip()

    train_base = Path(train_root)
    checkpoints: list[CheckpointEntry] = []
    for run_key in report["runs"].keys():
        parsed = parse_run_key(run_key, aliases=aliases, default_model=inferred_model)
        if parsed is None:
            continue
        model_name, reward_name = parsed
        canonical = aliases.get(run_key, f"{model_name}/{reward_name}")

        src_path: Path | None = None
        if checkpoint_paths:
            for lookup in (run_key, canonical, f"{model_name}/{reward_name}"):
                if lookup in checkpoint_paths:
                    src_path = Path(checkpoint_paths[lookup])
                    break
        if src_path is None:
            ckpt_filename = MODEL_REGISTRY[model_name].checkpoint_filename
            src_path = train_base / target_key / model_name / reward_name / str(seed) / ckpt_filename

        safe_name = "policy.json" if run_key == "policy" else f"{run_key.replace('/', '__').replace(':', '__')}.json"
        checkpoints.append(
            CheckpointEntry(
                policy_key=run_key,
                model=model_name,
                reward=reward_name,
                source_path=src_path,
                archive_filename=safe_name,
            )
        )

    return FitBundleSpec(
        target_key=target_key,
        seed=int(seed),
        report=dict(report),
        checkpoints=checkpoints,
        subdir=subdir,
        primary_key="policy",
        training_extra=training_extra,
    )


def save_fit_directory(
    directory: str | Path,
    fit: FitBundleSpec,
    *,
    cfg: dict[str, Any] | None = None,
    run_self_verify: bool = False,
) -> Path:
    """Write a complete export directory for one (target, seed) evaluation report."""
    cfg = cfg if cfg is not None else load_config()
    dest = Path(directory)
    dest.mkdir(parents=True, exist_ok=True)

    design = build_design(fit.target_key, cfg)
    settings = build_settings(cfg)
    episodes = int(fit.report["declaration"]["episodes"])
    plan = make_evaluation_plan(fit.target_key, episodes=episodes, cfg=cfg)
    if plan.digest != fit.report["declaration_sha256"]:
        raise ValueError(
            f"EvaluationPlan digest mismatch for target={fit.target_key!r}: "
            f"built {plan.digest} vs report {fit.report['declaration_sha256']}"
        )

    design.save(dest / "target.json")
    plan.save(dest / "evaluation-plan.json")
    export_report(fit.report, dest)

    loaders_manifest: dict[str, dict[str, Any]] = {}
    for entry in fit.checkpoints:
        src = Path(entry.source_path)
        if not src.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {src}")
        filename = entry.resolved_filename()
        dst_ckpt = dest / filename
        shutil.copy2(src, dst_ckpt)
        loaders_manifest[entry.policy_key] = {
            "model": entry.model,
            "reward": entry.reward,
            "file": filename,
            "sha256": sha256_file(dst_ckpt),
        }

    saved_run_keys = list(fit.report["runs"].keys())
    comparators_present = [k for k in cfg.get("comparators", []) if k in saved_run_keys]
    baselines_present = [k for k in cfg.get("baselines", []) if k in saved_run_keys]

    training_doc: dict[str, Any] = {
        "backend": cfg["backend"],
        "target_key": fit.target_key,
        "target_name": design.name,
        "seed": int(fit.seed),
        "primary_key": fit.primary_key,
        "primary_policy_name": fit.report.get("primary_policy_name"),
        "policy_aliases": fit.report.get("policy_aliases", {}),
        "settings": asdict(settings),
        "evaluation_seed": int(fit.report["evaluation_seed"]),
        "evaluation_digest": plan.digest,
        "evaluation_episodes": episodes,
        "train_steps": int(cfg["train"]["steps"]),
        "train_seeds": [int(s) for s in cfg["train"]["seeds"]],
        "loaders": loaders_manifest,
        "comparators": comparators_present,
        "baselines": baselines_present,
        "reward_specs": all_reward_specs(),
        "versions": software_versions(),
        "provenance": collect_provenance(),
    }
    if fit.training_extra:
        training_doc.update(dict(fit.training_extra))
    write_json_atomic(dest / "training.json", training_doc)

    policy_source = render_fabrication_policy_source(loaders_manifest, primary_key=fit.primary_key)
    policy_file = dest / "fabrication_policy.py"
    policy_file.write_text(policy_source, encoding="utf-8")

    if run_self_verify:
        runpy.run_path(str(policy_file), run_name="__main__")

    return dest


def _copy_y_lab_sources(dest_root: Path, *, source_dir: Path = Y_LAB_DIR) -> list[str]:
    """Copy y_lab source modules and config.json into the archive (excluding caches)."""
    dest_pkg = dest_root / "y_lab"
    dest_pkg.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for item in sorted(source_dir.iterdir()):
        if item.name == "__pycache__" or item.name.startswith("."):
            continue
        if item.is_file() and item.suffix in (".py", ".json"):
            shutil.copy2(item, dest_pkg / item.name)
            copied.append(f"y_lab/{item.name}")
    return copied


def package_submission(
    *,
    main_fit: FitBundleSpec,
    extra_fits: Sequence[FitBundleSpec] = (),
    output_zip: str | Path,
    cfg: dict[str, Any] | None = None,
    analysis_files: Sequence[str | Path] = (),
    figures_dir: str | Path | None = None,
    report_md_path: str | Path | None = None,
    notebook_path: str | Path | None = None,
    staging_dir: str | Path | None = None,
    run_self_verify: bool = False,
) -> dict[str, Any]:
    """Build ``fabrication.zip`` from an isolated staging directory.

    Layout inside ``fabrication.zip``:
    - Root: main preselected example (target ``y``, seed ``101``) with ``report.html``,
      ``report.json``, ``evaluation-plan.json``, ``target.json``, ``training.json``,
      checkpoints, and ``fabrication_policy.py``.
    - Subdirectories (e.g., ``seed-211/``, ``seed-307/``, ``y-risk/seed-101/``,
      ``y-risk/seed-211/``, ``y-risk/seed-307/``): each self-contained with its own
      ``report.html``, ``report.json``, checkpoints, and ``fabrication_policy.py``.
    - ``y_lab/``: bundled model and helper source modules for standalone execution.
    - ``analysis/``: frozen comparison tables, selection record, reward ablations.
    - ``figures/``: generated matplotlib PNG figures.
    - ``REPORT.md`` and ``MANIFEST.json`` at archive root.
    """
    cfg = cfg if cfg is not None else load_config()
    zip_path = Path(output_zip).resolve()
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    owns_staging = staging_dir is None
    stage = Path(tempfile.mkdtemp(prefix="atomfab-bundle-")) if owns_staging else Path(staging_dir)
    stage.mkdir(parents=True, exist_ok=True)

    try:
        copied_sources = _copy_y_lab_sources(stage)

        export_dirs: list[str] = []
        # Main fit goes in archive root
        save_fit_directory(stage, main_fit, cfg=cfg, run_self_verify=run_self_verify)
        export_dirs.append(".")

        # Additional seeds and y-risk fits go in subdirectories
        for fit in extra_fits:
            rel_sub = fit.subdir.strip("/") if fit.subdir else (
                f"seed-{fit.seed}" if fit.target_key == main_fit.target_key else f"{fit.target_key}/seed-{fit.seed}"
            )
            save_fit_directory(stage / rel_sub, fit, cfg=cfg, run_self_verify=run_self_verify)
            export_dirs.append(rel_sub)

        if analysis_files:
            analysis_dest = stage / "analysis"
            analysis_dest.mkdir(parents=True, exist_ok=True)
            for src_path in analysis_files:
                src = Path(src_path)
                if src.is_file():
                    shutil.copy2(src, analysis_dest / src.name)

        if figures_dir is not None:
            fig_src = Path(figures_dir)
            if fig_src.is_dir():
                fig_dest = stage / "figures"
                fig_dest.mkdir(parents=True, exist_ok=True)
                for fig_file in sorted(fig_src.iterdir()):
                    if fig_file.is_file() and fig_file.suffix.lower() in (".png", ".svg", ".pdf"):
                        shutil.copy2(fig_file, fig_dest / fig_file.name)

        if report_md_path is not None and Path(report_md_path).is_file():
            shutil.copy2(Path(report_md_path), stage / "REPORT.md")

        if notebook_path is not None and Path(notebook_path).is_file():
            shutil.copy2(Path(notebook_path), stage / Path(notebook_path).name)

        # Write archive MANIFEST.json with file inventory and SHA-256 digests
        file_hashes: dict[str, str] = {}
        for item in sorted(stage.rglob("*")):
            if item.is_file() and item.name != "MANIFEST.json":
                rel = item.relative_to(stage).as_posix()
                file_hashes[rel] = sha256_file(item)

        manifest = {
            "format": "atomfab-y-lab-bundle-v1",
            "main_target": main_fit.target_key,
            "main_seed": int(main_fit.seed),
            "export_directories": export_dirs,
            "y_lab_sources": copied_sources,
            "provenance": collect_provenance(),
            "files": file_hashes,
        }
        write_json_atomic(stage / "MANIFEST.json", manifest)

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for item in sorted(stage.rglob("*")):
                if item.is_file():
                    archive.write(item, item.relative_to(stage).as_posix())

        return {
            "archive_path": str(zip_path),
            "archive_sha256": sha256_file(zip_path),
            "archive_bytes": zip_path.stat().st_size,
            "export_directories": export_dirs,
            "file_count": len(file_hashes) + 1,
        }
    finally:
        if owns_staging:
            shutil.rmtree(stage, ignore_errors=True)


def extract_and_verify_archive(
    zip_path: str | Path,
    extract_dir: str | Path,
    *,
    python_executable: str | Path | None = None,
    timeout_s: int = 900,
) -> dict[str, Any]:
    """Extract ``fabrication.zip`` outside the repo and run every ``fabrication_policy.py``.

    Runs each script in a clean subprocess with ``PYTHONPATH`` removed so that
    standalone execution using only the extracted archive + installed packages
    is strictly verified.
    """
    archive = Path(zip_path).resolve()
    dest = Path(extract_dir).resolve()
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(dest)

    py = str(python_executable or sys.executable)
    policy_scripts = sorted(dest.rglob("fabrication_policy.py"))
    if not policy_scripts:
        raise FileNotFoundError(f"No fabrication_policy.py found inside extracted archive {dest}")

    import os
    from y_lab.contract import WORKER_ENV_VARS

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env.update(WORKER_ENV_VARS)

    results: list[dict[str, Any]] = []
    for script in policy_scripts:
        rel_dir = script.parent.relative_to(dest).as_posix()
        html_path = script.parent / "report.html"
        if not html_path.is_file() or html_path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty report.html in {rel_dir}")
        proc = subprocess.run(
            [py, str(script)],
            cwd=str(script.parent),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        entry = {
            "directory": rel_dir,
            "script": str(script),
            "report_html_bytes": html_path.stat().st_size,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
        results.append(entry)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Standalone replay verification failed in {rel_dir} (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

    return {
        "archive_path": str(archive),
        "extract_dir": str(dest),
        "verified_directories": len(results),
        "results": results,
    }


__all__ = [
    "COMPARATOR_REGISTRY",
    "CheckpointEntry",
    "CheckedPolicy",
    "FitBundleSpec",
    "LOADERS",
    "build_fit_spec_from_report",
    "evaluation_policies",
    "extract_and_verify_archive",
    "load_policy_checkpoint",
    "package_submission",
    "parse_run_key",
    "policy",
    "render_fabrication_policy_source",
    "save_fit_directory",
    "verify_export_dir",
]
