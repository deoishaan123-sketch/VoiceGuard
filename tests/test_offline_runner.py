import json
from pathlib import Path

import pytest

from tests.evaluation.offline_runner import (
    NoEvaluationDataError,
    OfflineEvaluationRunner,
    ensure_evaluation_data,
    load_manifest,
)


def _valid_item() -> dict[str, str]:
    return {
        "id": "sample-1",
        "path": "audio/sample.wav",
        "sha256": "0" * 64,
        "label": "spoof",
        "category": "synthetic",
        "split": "calibration",
        "source": "future-approved-source",
        "license_or_consent": "future-approved-consent",
        "speaker_id": "speaker-1",
        "attack_type": "tts",
    }


def _write_manifest(path: Path, items: list[dict[str, str]], *, dataset_root: str | None = None) -> Path:
    document: dict[str, object] = {"manifest_version": "1.0", "items": items}
    if dataset_root is not None:
        document["dataset_root"] = dataset_root
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_manifest_accepts_labels_splits_and_optional_metadata(tmp_path: Path) -> None:
    manifest = load_manifest(_write_manifest(tmp_path / "manifest.json", [_valid_item()]))

    item = manifest.items[0]
    assert item.label == "spoof"
    assert item.split == "calibration"
    assert item.speaker_id == "speaker-1"
    assert item.attack_type == "tts"


def test_manifest_resolves_an_explicit_dataset_root(tmp_path: Path) -> None:
    manifest = load_manifest(
        _write_manifest(tmp_path / "manifests" / "manifest.json", [_valid_item()], dataset_root="../dataset")
    )

    assert manifest.dataset_root == (tmp_path / "dataset").resolve()


def test_manifest_rejects_an_absolute_dataset_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be relative"):
        load_manifest(_write_manifest(tmp_path / "manifest.json", [_valid_item()], dataset_root=str(tmp_path)))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("label", "not_applicable", "Invalid label"),
        ("split", "production", "Invalid split"),
        ("category", "unknown", "Invalid category"),
    ],
)
def test_manifest_rejects_invalid_label_or_split(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    item = _valid_item()
    item[field] = value

    with pytest.raises(ValueError, match=message):
        load_manifest(_write_manifest(tmp_path / "manifest.json", [item]))


def test_manifest_rejects_missing_required_field(tmp_path: Path) -> None:
    item = _valid_item()
    del item["sha256"]

    with pytest.raises(ValueError, match="missing: sha256"):
        load_manifest(_write_manifest(tmp_path / "manifest.json", [item]))


def test_empty_manifest_is_a_clear_no_data_condition(tmp_path: Path) -> None:
    manifest = load_manifest(_write_manifest(tmp_path / "manifest.json", []))

    with pytest.raises(NoEvaluationDataError, match="NO EVALUATION DATA AVAILABLE"):
        ensure_evaluation_data(manifest)
    with pytest.raises(NoEvaluationDataError, match="NO EVALUATION DATA AVAILABLE"):
        OfflineEvaluationRunner().run(manifest)
