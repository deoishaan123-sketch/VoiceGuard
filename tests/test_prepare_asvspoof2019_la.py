"""Tests for the strict, protocol-driven ASVspoof LA preparation step."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from prepare_asvspoof2019_la import PROTOCOL_NAMES, build_manifest


def _protocol_path(root: Path, split: str) -> Path:
    return root / "ASVspoof2019_LA_cm_protocols" / PROTOCOL_NAMES[split]


def _write_protocol(root: Path, split: str, rows: list[str]) -> None:
    path = _protocol_path(root, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_flac(root: Path, split: str, utterance_id: str, samples: np.ndarray) -> Path:
    path = root / f"ASVspoof2019_LA_{split}" / "flac" / f"{utterance_id}.flac"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, samples, 16_000, format="FLAC", subtype="PCM_16")
    return path


def _valid_root(tmp_path: Path) -> Path:
    root = tmp_path / "LA"
    _write_protocol(root, "dev", ["LA_D_100001 dev_001 env - bonafide"])
    _write_protocol(root, "eval", ["LA_E_100001 eval_001 env A07 spoof"])
    _write_flac(root, "dev", "dev_001", np.arange(320, dtype=np.int16))
    _write_flac(root, "eval", "eval_001", np.arange(320, 0, -1, dtype=np.int16))
    return root


def test_build_manifest_decodes_audio_and_preserves_protocol_metadata(tmp_path: Path) -> None:
    root = _valid_root(tmp_path)
    output = tmp_path / "manifest.json"

    summary = build_manifest(root, output)

    manifest = __import__("json").loads(output.read_text(encoding="utf-8"))
    assert summary["missing_or_corrupt_files"] == 0
    assert summary["duplicate_hashes"] == {}
    assert summary["speaker_overlap_between_splits"] == {}
    assert manifest["provenance"]["protocol_sha256"]
    assert manifest["items"][0]["speaker_id"] == "LA_D_100001"
    assert manifest["items"][1]["attack_id"] == "A07"
    assert manifest["items"][1]["split"] == "held_out"


def test_corrupt_flac_is_a_hard_failure(tmp_path: Path) -> None:
    root = _valid_root(tmp_path)
    corrupt = root / "ASVspoof2019_LA_dev" / "flac" / "dev_001.flac"
    corrupt.write_bytes(b"fLaC-not-a-valid-flac")

    with pytest.raises(ValueError, match="unreadable or corrupt FLAC"):
        build_manifest(root, tmp_path / "manifest.json")


def test_duplicate_audio_hash_is_a_hard_failure(tmp_path: Path) -> None:
    root = _valid_root(tmp_path)
    source = root / "ASVspoof2019_LA_dev" / "flac" / "dev_001.flac"
    duplicate = root / "ASVspoof2019_LA_eval" / "flac" / "eval_001.flac"
    duplicate.write_bytes(source.read_bytes())

    with pytest.raises(ValueError, match="duplicate audio hashes"):
        build_manifest(root, tmp_path / "manifest.json")


def test_speaker_overlap_is_a_hard_failure(tmp_path: Path) -> None:
    root = _valid_root(tmp_path)
    _write_protocol(root, "eval", ["LA_D_100001 eval_001 env A07 spoof"])

    with pytest.raises(ValueError, match="Speaker leakage"):
        build_manifest(root, tmp_path / "manifest.json")


@pytest.mark.parametrize(
    ("dev_rows", "eval_rows", "message"),
    [
        (["LA_D_100001 dev_001 env -"], ["LA_E_100001 eval_001 env A07 spoof"], "five official protocol fields"),
        (
            ["LA_D_100001 same_id env - bonafide"],
            ["LA_E_100001 same_id env A07 spoof"],
            "duplicate utterance IDs",
        ),
    ],
)
def test_invalid_protocol_rows_and_duplicate_ids_are_hard_failures(
    tmp_path: Path, dev_rows: list[str], eval_rows: list[str], message: str
) -> None:
    root = tmp_path / "LA"
    _write_protocol(root, "dev", dev_rows)
    _write_protocol(root, "eval", eval_rows)
    if "same_id" in " ".join(dev_rows):
        _write_flac(root, "dev", "same_id", np.arange(320, dtype=np.int16))
        _write_flac(root, "eval", "same_id", np.arange(320, 0, -1, dtype=np.int16))

    with pytest.raises(ValueError, match=message):
        build_manifest(root, tmp_path / "manifest.json")
