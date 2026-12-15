"""Controlled, experiment-only AASIST-L fine-tuning runner.

This runner intentionally reuses the pinned upstream AASIST architecture, datasets,
optimizer utilities, and fixed-length waveform preprocessing. It never imports an
evaluation loader and requires --run before any gradient update can occur.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
from collections import Counter
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


EXPERIMENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_ROOT.parents[1]
UPSTREAM_ROOT = PROJECT_ROOT / "models" / "aasist-source"
PRODUCTION_MODEL_ROOT = PROJECT_ROOT / "models"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_config(config_path: Path) -> dict[str, Any]:
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid experiment configuration: {config_path}") from error


def _resolve(config_path: Path, configured_path: str) -> Path:
    candidate = (config_path.parent / configured_path).resolve()
    if not candidate.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"Configured path escapes the VoxGuard project: {candidate}")
    return candidate


def _protocol_count(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _validate_config(config_path: Path, config: dict[str, Any]) -> dict[str, Path]:
    starting = config["starting_model"]
    dataset = config["dataset"]
    paths = {
        "starting_checkpoint": _resolve(config_path, starting["path"]),
        "dataset_root": _resolve(config_path, dataset["root"]),
        "train_audio": _resolve(config_path, str(Path(dataset["root"]) / dataset["train"]["audio_dir"])),
        "train_protocol": _resolve(config_path, str(Path(dataset["root"]) / dataset["train"]["protocol"])),
        "dev_audio": _resolve(config_path, str(Path(dataset["root"]) / dataset["dev"]["audio_dir"])),
        "dev_protocol": _resolve(config_path, str(Path(dataset["root"]) / dataset["dev"]["protocol"])),
        "eval_audio": _resolve(config_path, str(Path(dataset["root"]) / dataset["eval"]["audio_dir"])),
        "eval_protocol": _resolve(config_path, str(Path(dataset["root"]) / dataset["eval"]["protocol"])),
        "output_root": _resolve(config_path, config["output"]["root"]),
    }

    for name in ("starting_checkpoint", "train_protocol", "dev_protocol", "eval_protocol"):
        if not paths[name].is_file():
            raise FileNotFoundError(f"Required file is missing: {paths[name]}")
    for name in ("dataset_root", "train_audio", "dev_audio", "eval_audio"):
        if not paths[name].is_dir():
            raise FileNotFoundError(f"Required directory is missing: {paths[name]}")

    partition_paths = {paths[name] for name in ("train_audio", "dev_audio", "eval_audio")}
    if len(partition_paths) != 3:
        raise ValueError("Train, dev, and eval audio paths must be distinct.")
    if config["dataset"]["eval"].get("use_during_training") is not False:
        raise ValueError("Eval usage must be explicitly disabled for fine-tuning.")
    if paths["output_root"].is_relative_to(PRODUCTION_MODEL_ROOT):
        raise ValueError("Experiment outputs may not be written under models/.")

    expected_hash = str(starting["sha256"]).lower()
    actual_hash = _sha256_file(paths["starting_checkpoint"]).lower()
    if actual_hash != expected_hash:
        raise ValueError("Starting checkpoint SHA-256 does not match the approved official checkpoint.")

    for split in ("train", "dev", "eval"):
        expected = int(dataset[split]["expected_samples"])
        actual = _protocol_count(paths[f"{split}_protocol"])
        if actual != expected:
            raise ValueError(f"{split} protocol has {actual} trials; expected {expected}.")

    return paths


def _validation_summary(config: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    return {
        "status": "validated_no_training_started",
        "starting_checkpoint": str(paths["starting_checkpoint"]),
        "starting_checkpoint_sha256": _sha256_file(paths["starting_checkpoint"]),
        "train_samples": _protocol_count(paths["train_protocol"]),
        "dev_samples": _protocol_count(paths["dev_protocol"]),
        "eval_samples": _protocol_count(paths["eval_protocol"]),
        "train_audio": str(paths["train_audio"]),
        "dev_audio": str(paths["dev_audio"]),
        "eval_audio": str(paths["eval_audio"]),
        "output_root": str(paths["output_root"]),
        "eval_use_during_training": config["dataset"]["eval"]["use_during_training"],
    }


def _load_training_dependencies() -> dict[str, Any]:
    if str(UPSTREAM_ROOT) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_ROOT))
    try:
        import numpy as np
        import soundfile as sf
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader

        from data_utils import Dataset_ASVspoof2019_devNeval, Dataset_ASVspoof2019_train, genSpoof_list, pad_random
        from evaluation import compute_eer
        from utils import create_optimizer, seed_worker, set_seed, str_to_bool
    except ImportError as error:
        raise RuntimeError(
            "Missing fine-tuning dependency. Install the documented environment before using --run."
        ) from error
    return locals()


class _GainAugmentedTrainingDataset:
    """Training-only wrapper that leaves the upstream dataset source untouched."""

    def __init__(
        self,
        dataset_type: Any,
        list_ids: list[str],
        labels: dict[str, int],
        base_dir: Path,
        *,
        apply_random_gain: Any,
        np: Any,
        sf: Any,
        torch: Any,
        pad_random: Any,
        min_gain: float,
        max_gain: float,
    ) -> None:
        self._dataset = dataset_type(list_ids, labels, base_dir)
        self._apply_random_gain = apply_random_gain
        self._np = np
        self._sf = sf
        self._torch = torch
        self._pad_random = pad_random
        self._min_gain = min_gain
        self._max_gain = max_gain

    def __len__(self) -> int:
        return len(self._dataset.list_IDs)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        key = self._dataset.list_IDs[index]
        waveform, _ = self._sf.read(str(self._dataset.base_dir / f"flac/{key}.flac"))
        waveform = self._pad_random(waveform, self._dataset.cut)
        gain_seed = int(self._np.random.randint(0, 2**32, dtype=self._np.uint32))
        waveform, _ = self._apply_random_gain(
            waveform,
            self._np.random.default_rng(gain_seed),
            self._min_gain,
            self._max_gain,
        )
        return self._torch.Tensor(waveform), self._dataset.labels[key]


def _make_train_dev_loaders(config: dict[str, Any], paths: dict[str, Path], deps: dict[str, Any]) -> tuple[Any, Any, dict[str, int]]:
    DataLoader = deps["DataLoader"]
    DatasetTrain = deps["Dataset_ASVspoof2019_train"]
    DatasetDev = deps["Dataset_ASVspoof2019_devNeval"]
    gen_spoof_list = deps["genSpoof_list"]
    seed_worker = deps["seed_worker"]
    torch = deps["torch"]

    train_labels, train_ids = gen_spoof_list(paths["train_protocol"], is_train=True, is_eval=False)
    dev_labels, dev_ids = gen_spoof_list(paths["dev_protocol"], is_train=False, is_eval=False)
    generator = torch.Generator()
    generator.manual_seed(int(config["training"]["seed"]))
    batch_size = int(config["training"]["batch_size"])
    gain_augmentation = config["training"].get("gain_augmentation", {})
    if gain_augmentation.get("enabled"):
        if str(EXPERIMENT_ROOT) not in sys.path:
            sys.path.insert(0, str(EXPERIMENT_ROOT))
        from b3_gain_augmentation.gain_augmentation import apply_random_gain

        train_dataset = _GainAugmentedTrainingDataset(
            DatasetTrain,
            train_ids,
            train_labels,
            paths["train_audio"].parent,
            apply_random_gain=apply_random_gain,
            np=deps["np"],
            sf=deps["sf"],
            torch=torch,
            pad_random=deps["pad_random"],
            min_gain=float(gain_augmentation["min_gain"]),
            max_gain=float(gain_augmentation["max_gain"]),
        )
    else:
        train_dataset = DatasetTrain(train_ids, train_labels, paths["train_audio"].parent)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    dev_loader = DataLoader(
        DatasetDev(dev_ids, paths["dev_audio"].parent),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=True,
    )
    return train_loader, dev_loader, dev_labels


def _train_epoch(train_loader: Any, model: Any, optimizer: Any, scheduler: Any, config: dict[str, Any], deps: dict[str, Any], device: Any) -> float:
    torch = deps["torch"]
    nn = deps["nn"]
    str_to_bool = deps["str_to_bool"]
    model.train()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([0.1, 0.9], dtype=torch.float32, device=device))
    total_loss = 0.0
    total_items = 0
    total_batches = len(train_loader)
    for batch_index, (batch_x, batch_y) in enumerate(train_loader, 1):
        if batch_index == 1 or batch_index % 100 == 0 or batch_index == total_batches:
            print(f"Training batch {batch_index}/{total_batches}", flush=True)
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.view(-1).to(device=device, dtype=torch.int64, non_blocking=True)
        _, logits = model(batch_x, Freq_aug=str_to_bool(str(config["training"]["freq_aug"])))
        loss = criterion(logits, batch_y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += float(loss.item()) * batch_x.size(0)
        total_items += batch_x.size(0)
    if not total_items:
        raise RuntimeError("Training DataLoader produced no batches; reduce batch size.")
    return total_loss / total_items


def _validate_dev(dev_loader: Any, dev_labels: dict[str, int], model: Any, deps: dict[str, Any], device: Any) -> dict[str, Any]:
    compute_eer = deps["compute_eer"]
    torch = deps["torch"]
    model.eval()
    bonafide_scores: list[float] = []
    spoof_scores: list[float] = []
    with torch.no_grad():
        for batch_x, utt_ids in dev_loader:
            _, logits = model(batch_x.to(device, non_blocking=True))
            scores = logits[:, 1].detach().cpu().tolist()
            for utterance_id, score in zip(utt_ids, scores):
                if dev_labels[utterance_id] == 1:
                    bonafide_scores.append(float(score))
                else:
                    spoof_scores.append(float(score))
    if not bonafide_scores or not spoof_scores:
        raise RuntimeError("Dev validation requires both bonafide and spoof trials.")
    eer, threshold = compute_eer(deps["np"].asarray(bonafide_scores), deps["np"].asarray(spoof_scores))
    return {
        "dev_eer_percent": float(eer * 100),
        "dev_eer_threshold": float(threshold),
        "dev_bonafide_samples": len(bonafide_scores),
        "dev_spoof_samples": len(spoof_scores),
    }


def _run_directory(paths: dict[str, Path]) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    candidate = paths["output_root"] / f"run_{timestamp}"
    if candidate.exists():
        raise FileExistsError(f"Refusing to reuse an existing experiment directory: {candidate}")
    return candidate


def _environment_metadata(deps: dict[str, Any]) -> dict[str, Any]:
    torch = deps["torch"]
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_version": torch.version.cuda,
        "gpu_names": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
    }


def _save_checkpoint(path: Path, *, epoch: int, model: Any, optimizer: Any, scheduler: Any, record: dict[str, Any], config: dict[str, Any], deps: dict[str, Any]) -> None:
    deps["torch"].save(
        {
            "checkpoint_kind": "VoxGuard experiment checkpoint",
            "starting_model_identity": config["starting_model"]["identity"],
            "starting_checkpoint_sha256": config["starting_model"]["sha256"],
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "metrics": record,
            "training_config": config["training"],
        },
        path,
    )


def run(config_path: Path, config: dict[str, Any], paths: dict[str, Path]) -> None:
    deps = _load_training_dependencies()
    torch = deps["torch"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this controlled AASIST-L experiment.")

    run_dir = _run_directory(paths)
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, run_dir / "config.json")

    upstream_utils = deps["set_seed"], deps["create_optimizer"]
    set_seed, create_optimizer = upstream_utils
    seed_config = {
        "cudnn_deterministic_toggle": str(config["training"]["cudnn_deterministic"]),
        "cudnn_benchmark_toggle": str(config["training"]["cudnn_benchmark"]),
    }
    set_seed(int(config["training"]["seed"]), seed_config)
    device = torch.device("cuda")

    from models.AASIST import Model

    model = Model(config["model_config"]).to(device)
    # This read-only load is deliberately before optimizer construction.
    state = torch.load(paths["starting_checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)

    train_loader, dev_loader, dev_labels = _make_train_dev_loaders(config, paths, deps)
    optim_config = {
        "optimizer": config["training"]["optimizer"]["name"],
        "base_lr": config["training"]["optimizer"]["base_lr"],
        "betas": config["training"]["optimizer"]["betas"],
        "weight_decay": config["training"]["optimizer"]["weight_decay"],
        "amsgrad": str(config["training"]["optimizer"]["amsgrad"]),
        "scheduler": config["training"]["scheduler"]["name"],
        "lr_min": config["training"]["scheduler"]["lr_min"],
        "epochs": config["training"]["num_epochs"],
        "steps_per_epoch": len(train_loader),
    }
    optimizer, scheduler = create_optimizer(model.parameters(), optim_config)

    metadata = {
        **_validation_summary(config, paths),
        **_environment_metadata(deps),
        "run_directory": str(run_dir),
        "selection_metric": "dev_eer_percent_only",
        "eval_loader_created": False,
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    best_dev_eer = float("inf")
    history_path = run_dir / "history.jsonl"
    for epoch in range(1, int(config["training"]["num_epochs"]) + 1):
        train_loss = _train_epoch(train_loader, model, optimizer, scheduler, config, deps, device)
        dev_metrics = _validate_dev(dev_loader, dev_labels, model, deps, device)
        record = {"epoch": epoch, "training_loss": train_loss, **dev_metrics}
        with history_path.open("a", encoding="utf-8") as history:
            history.write(json.dumps(record) + "\n")
        epoch_checkpoint = checkpoints_dir / f"epoch_{epoch:03d}.pt"
        _save_checkpoint(epoch_checkpoint, epoch=epoch, model=model, optimizer=optimizer, scheduler=scheduler, record=record, config=config, deps=deps)
        if record["dev_eer_percent"] < best_dev_eer:
            best_dev_eer = record["dev_eer_percent"]
            _save_checkpoint(checkpoints_dir / "best_dev.pt", epoch=epoch, model=model, optimizer=optimizer, scheduler=scheduler, record=record, config=config, deps=deps)


def main() -> int:
    parser = argparse.ArgumentParser(description="Controlled VoxGuard AASIST-L fine-tuning experiment")
    parser.add_argument("--config", type=Path, default=EXPERIMENT_ROOT / "config.json")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--run", action="store_true", help="Required to permit gradient updates.")
    args = parser.parse_args()
    if args.validate_only and args.run:
        parser.error("Choose either --validate-only or --run, not both.")
    config_path = args.config.resolve()
    config = _read_config(config_path)
    paths = _validate_config(config_path, config)
    if args.validate_only or not args.run:
        print(json.dumps(_validation_summary(config, paths), indent=2))
        return 0
    run(config_path, config, paths)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError, OSError, KeyError) as error:
        print(f"Experiment aborted: {error}", file=sys.stderr)
        raise SystemExit(2) from error



