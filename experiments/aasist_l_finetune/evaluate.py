"""Experiment-only held-out evaluator for a VoxGuard AASIST-L checkpoint.

The evaluator reuses the upstream AASIST model and its fixed 64,600-sample
evaluation dataset preprocessing. Full evaluation is impossible without --run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


EXPERIMENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_ROOT.parents[1]
UPSTREAM_ROOT = PROJECT_ROOT / "models" / "aasist-source"
RUNS_ROOT = EXPERIMENT_ROOT / "runs"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid JSON file: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _under_run_root(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(RUNS_ROOT.resolve()):
        raise ValueError(f"Checkpoint must be under the experiment runs directory: {resolved}")
    return resolved


def _load_dependencies() -> dict[str, Any]:
    if str(UPSTREAM_ROOT) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_ROOT))
    try:
        import numpy as np
        import torch
        from data_utils import Dataset_ASVspoof2019_devNeval, genSpoof_list
        from evaluation import calculate_tDCF_EER, compute_eer
    except ImportError as error:
        raise RuntimeError("The AASIST evaluation environment is unavailable.") from error
    return locals()


def _safe_state_dict(checkpoint_path: Path, deps: dict[str, Any]) -> dict[str, Any]:
    """Read only the trusted wrapper's tensors with PyTorch restricted loading.

    Training history stored one NumPy float64 scalar in ``metrics``. PyTorch's
    restricted loader also needs that scalar's dtype reconstruction classes.
    Only those three NumPy globals are allowlisted; unsafe pickle loading is
    never used. The returned state dict is checked to contain tensors only.
    """

    torch = deps["torch"]
    np = deps["np"]
    scalar_type = np._core.multiarray.scalar
    float64_dtype_type = type(np.dtype("float64"))
    try:
        with torch.serialization.safe_globals([scalar_type, np.dtype, float64_dtype_type]):
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError("Restricted checkpoint loading failed; refusing unsafe deserialization.") from error
    if not isinstance(payload, dict) or payload.get("checkpoint_kind") != "VoxGuard experiment checkpoint":
        raise ValueError("Checkpoint is not a recognized VoxGuard experiment checkpoint.")
    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint does not contain a model_state_dict.")
    if any(not isinstance(value, torch.Tensor) for value in state_dict.values()):
        raise ValueError("model_state_dict contains a non-tensor value.")
    return state_dict


def _configuration(config_path: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    config = _read_json(config_path)
    dataset = config.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("Experiment config has no dataset section.")
    dataset_root = (config_path.parent / dataset["root"]).resolve()
    eval_config = dataset.get("eval")
    if not isinstance(eval_config, dict) or eval_config.get("use_during_training") is not False:
        raise ValueError("Experiment config must preserve eval as held-out.")
    paths = {
        "dataset_root": dataset_root,
        "eval_audio": (dataset_root / eval_config["audio_dir"]).resolve(),
        "eval_protocol": (dataset_root / eval_config["protocol"]).resolve(),
        "asv_scores": (dataset_root / "ASVspoof2019_LA_asv_scores" / "ASVspoof2019.LA.asv.eval.gi.trl.scores.txt").resolve(),
    }
    for name in ("dataset_root", "eval_audio"):
        if not paths[name].is_dir():
            raise FileNotFoundError(f"Missing eval directory: {paths[name]}")
    for name in ("eval_protocol", "asv_scores"):
        if not paths[name].is_file():
            raise FileNotFoundError(f"Missing eval protocol/support file: {paths[name]}")
    return config, paths


def _build_model(config: dict[str, Any], checkpoint_path: Path, deps: dict[str, Any]) -> Any:
    torch = deps["torch"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this AASIST-L evaluator.")
    state_dict = _safe_state_dict(checkpoint_path, deps)
    from models.AASIST import Model

    model = Model(config["model_config"]).to(torch.device("cuda"))
    incompatibilities = model.load_state_dict(state_dict, strict=True)
    if incompatibilities.missing_keys or incompatibilities.unexpected_keys:
        raise ValueError("Checkpoint state dict did not load strictly into AASIST-L.")
    return model.eval()


def _eval_items(paths: dict[str, Path], deps: dict[str, Any]) -> tuple[Any, dict[str, int], list[str]]:
    # The upstream evaluation parser retains all official eval protocol trials.
    labels, item_ids = deps["genSpoof_list"](paths["eval_protocol"], is_train=False, is_eval=False)
    expected = 71_237
    if len(item_ids) != expected:
        raise ValueError(f"Eval protocol has {len(item_ids)} trials; expected {expected}.")
    dataset = deps["Dataset_ASVspoof2019_devNeval"](item_ids, paths["eval_audio"].parent)
    return dataset, labels, item_ids


def _score_batch(model: Any, batch: list[Any], deps: dict[str, Any]) -> list[float]:
    torch = deps["torch"]
    tensor = torch.stack(batch).to(torch.device("cuda"), non_blocking=True)
    with torch.no_grad():
        _, logits = model(tensor)
    return [float(value) for value in logits[:, 1].detach().cpu().tolist()]


def _metrics_module() -> Any:
    path = PROJECT_ROOT / "tests" / "evaluation" / "metrics.py"
    spec = importlib.util.spec_from_file_location("voxguard_eval_metrics", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load existing ROC-AUC metric utility.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _score_all(model: Any, dataset: Any, labels: dict[str, int], item_ids: list[str], batch_size: int, deps: dict[str, Any]) -> tuple[list[tuple[str, int, float]], list[dict[str, str]]]:
    scored: list[tuple[str, int, float]] = []
    failures: list[dict[str, str]] = []
    pending_tensors: list[Any] = []
    pending_ids: list[str] = []

    def flush() -> None:
        if not pending_tensors:
            return
        values = _score_batch(model, pending_tensors, deps)
        scored.extend((utterance_id, labels[utterance_id], value) for utterance_id, value in zip(pending_ids, values))
        pending_tensors.clear()
        pending_ids.clear()

    for index, utterance_id in enumerate(item_ids):
        try:
            waveform, upstream_id = dataset[index]
            if upstream_id != utterance_id:
                raise ValueError("Upstream dataset utterance ID mismatch.")
            pending_tensors.append(waveform)
            pending_ids.append(utterance_id)
            if len(pending_tensors) == batch_size:
                flush()
        except (OSError, RuntimeError, ValueError) as error:
            failures.append({"item_id": utterance_id, "reason": str(error)})
    flush()
    return scored, failures


def _write_full_result(output_dir: Path, checkpoint_path: Path, config: dict[str, Any], paths: dict[str, Path], scored: list[tuple[str, int, float]], failures: list[dict[str, str]], deps: dict[str, Any]) -> None:
    np = deps["np"]
    compute_eer = deps["compute_eer"]
    roc_auc = _metrics_module().roc_auc
    calculate_tdcf_eer = deps["calculate_tDCF_EER"]

    # The upstream t-DCF report groups spoof scores by attack source. Keep the
    # protocol's source column instead of emitting a placeholder in the score
    # file, while retaining the upstream four-column score-file layout.
    sources: dict[str, str] = {}
    for line in paths["eval_protocol"].read_text(encoding="utf-8").splitlines():
        _speaker, utterance_id, _unused, source, _label = line.split()
        sources[utterance_id] = source

    scores_path = output_dir / "eval_scores.txt"
    bonafide_scores = [score for _, label, score in scored if label == 1]
    spoof_scores = [score for _, label, score in scored if label == 0]
    with scores_path.open("w", encoding="utf-8") as handle:
        for utterance_id, label, score in scored:
            # This is the exact four-column layout expected by upstream t-DCF/EER code.
            handle.write(f"{utterance_id} {sources[utterance_id]} {'bonafide' if label == 1 else 'spoof'} {score}\n")

    if not bonafide_scores or not spoof_scores:
        raise RuntimeError("EER/ROC-AUC require both eval classes to score successfully.")
    eer, _unused_eer_threshold = compute_eer(np.asarray(bonafide_scores), np.asarray(spoof_scores))
    # Existing ROC-AUC utility is spoof-positive; negate the upstream bona-fide logit.
    auc = roc_auc([1 if label == 0 else 0 for _, label, _ in scored], [-score for _, _, score in scored])
    tdcf_report = output_dir / "t-DCF_EER.txt"
    tdcf: float | None
    tdcf_error: str | None = None
    try:
        # The upstream AASIST helper uses the NumPy 1.x alias ``np.float``.
        # Restore only that compatibility alias in this evaluator process; no
        # upstream or production file is changed.
        if not hasattr(np, "float"):
            np.float = float
        _eer_percent, tdcf = calculate_tdcf_eer(scores_path, paths["asv_scores"], tdcf_report, printout=True)
    except Exception as error:
        tdcf = None
        tdcf_error = str(error)

    counts = {"bonafide": len(bonafide_scores), "spoof": len(spoof_scores)}
    result = {
        "generated_at": datetime.now(UTC).isoformat(),
        "checkpoint_kind": "VoxGuard experiment checkpoint",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "protocol": str(paths["eval_protocol"]),
        "audio_directory": str(paths["eval_audio"]),
        "preprocessing": "upstream Dataset_ASVspoof2019_devNeval: soundfile read; first 64,600 samples or tiled repetition; no VAD",
        "total_eval_trials": 71_237,
        "successfully_scored_trials": len(scored),
        "failed_or_missing_trials": len(failures),
        "class_counts_scored": counts,
        "roc_auc_spoof_positive": float(auc),
        "eer_percent": float(eer * 100),
        "min_tdcf": float(tdcf) if tdcf is not None else None,
        "min_tdcf_error": tdcf_error,
        "selection_notice": "Eval metrics are reporting-only. No eval threshold or checkpoint selection is performed.",
        "model_config": config["model_config"],
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")


def _smoke_test(model: Any, paths: dict[str, Path], checkpoint_path: Path, config: dict[str, Any], output_dir: Path, deps: dict[str, Any]) -> None:
    dataset, labels, item_ids = _eval_items(paths, deps)
    for index, utterance_id in enumerate(item_ids):
        try:
            waveform, upstream_id = dataset[index]
            score = _score_batch(model, [waveform], deps)[0]
        except (OSError, RuntimeError, ValueError):
            continue
        payload = {
            "status": "smoke_test_passed",
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": _sha256(checkpoint_path),
            "utterance_id": upstream_id,
            "label": "bonafide" if labels[utterance_id] == 1 else "spoof",
            "upstream_preprocessing": "soundfile read; first 64,600 samples or tiled repetition",
            "output_shape": [1, 2],
            "bonafide_logit": score,
            "model_config": config["model_config"],
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "smoke_test.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return
    raise RuntimeError("No readable eval FLAC was available for the smoke test.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Held-out ASVspoof 2019 LA evaluator for a VoxGuard AASIST-L experiment")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--run", action="store_true", help="Required to evaluate all 71,237 held-out trials.")
    args = parser.parse_args()
    if args.smoke_test == args.run:
        parser.error("Choose exactly one of --smoke-test or --run.")

    checkpoint_path = _under_run_root(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    config_path = args.config.resolve()
    config, paths = _configuration(config_path)
    output_dir = checkpoint_path.parent.parent / "eval"
    model = _build_model(config, checkpoint_path, _load_dependencies())
    deps = _load_dependencies()
    if args.smoke_test:
        _smoke_test(model, paths, checkpoint_path, config, output_dir, deps)
    else:
        dataset, labels, item_ids = _eval_items(paths, deps)
        output_dir.mkdir(parents=True, exist_ok=True)
        scored, failures = _score_all(model, dataset, labels, item_ids, int(config["training"]["batch_size"]), deps)
        _write_full_result(output_dir, checkpoint_path, config, paths, scored, failures, deps)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError, OSError, KeyError) as error:
        print(f"Evaluation aborted: {error}", file=sys.stderr)
        raise SystemExit(2) from error
