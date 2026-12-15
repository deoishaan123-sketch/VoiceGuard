from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ModelUnavailableError(RuntimeError):
    """The required, verified local model artifact is not ready for inference."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Artifact:
    id: str
    path: Path
    sha256: str | None
    source: str


class ModelRegistry:
    """Reads public provenance metadata and blocks unchecked local weights."""

    def __init__(self, manifest_path: Path, model_root: Path) -> None:
        self._manifest_path = manifest_path
        self._model_root = model_root
        self._manifest: dict[str, Any] | None = None

    @property
    def manifest(self) -> dict[str, Any]:
        if self._manifest is None:
            try:
                # PowerShell 5.1 writes a UTF-8 BOM for `Set-Content -Encoding utf8`.
                # Accept that standard local-file representation while still rejecting malformed JSON.
                self._manifest = json.loads(self._manifest_path.read_text(encoding="utf-8-sig"))
            except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ModelUnavailableError("MODEL_MANIFEST.json is missing or invalid.") from error
        return self._manifest

    @property
    def version(self) -> str:
        return str(self.manifest.get("manifest_version", "unknown"))

    def artifact(self, artifact_id: str) -> Artifact:
        for definition in self.manifest.get("artifacts", []):
            if definition.get("id") == artifact_id:
                return Artifact(
                    id=artifact_id,
                    path=self._model_root / definition["path"],
                    sha256=definition.get("sha256"),
                    source=definition.get("source", "unknown"),
                )
        raise ModelUnavailableError(f"The {artifact_id} artifact is absent from the model manifest.")

    def require_verified(self, artifact_id: str) -> Artifact:
        artifact = self.artifact(artifact_id)
        if not artifact.path.is_file():
            raise ModelUnavailableError(f"Required local artifact is missing: {artifact.path.name}.")
        if not artifact.sha256:
            raise ModelUnavailableError(
                f"The SHA-256 for {artifact.path.name} has not been approved in the model manifest."
            )
        if sha256_file(artifact.path).lower() != artifact.sha256.lower():
            raise ModelUnavailableError(
                f"Checksum mismatch for {artifact.path.name}; inference was not started."
            )
        return artifact

    def require_source_checkout(self, artifact_id: str) -> Artifact:
        """Ensure the reviewed AASIST source checkout matches the manifest commit."""

        artifact = self.artifact(artifact_id)
        expected_commit = next(
            (
                item.get("git_commit")
                for item in self.manifest.get("artifacts", [])
                if item.get("id") == artifact_id
            ),
            None,
        )
        if not artifact.path.is_dir() or not expected_commit:
            raise ModelUnavailableError("Approved AASIST source commit is not available locally.")
        try:
            completed = subprocess.run(
                ["git", "-C", str(artifact.path), "rev-parse", "HEAD"],
                capture_output=True,
                check=False,
                text=True,
                timeout=5,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired) as error:
            raise ModelUnavailableError(
                "Git is required to verify the local AASIST source checkout."
            ) from error
        if completed.returncode != 0 or completed.stdout.strip().lower() != str(expected_commit).lower():
            raise ModelUnavailableError(
                "The local AASIST source checkout does not match the approved manifest commit."
            )
        return artifact

    def baseline_is_ready(self) -> bool:
        try:
            self.require_verified("aasist_l_checkpoint")
            self.require_verified("silero_vad_jit")
            source = self.require_source_checkout("aasist_source")
            return (source.path / "models" / "AASIST.py").is_file()
        except ModelUnavailableError:
            return False
