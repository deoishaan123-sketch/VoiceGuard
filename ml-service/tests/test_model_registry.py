from app.inference.model_registry import ModelRegistry
from app.settings import PROJECT_ROOT


def test_verified_checkpoint_accepts_powershell_bom_manifest() -> None:
    """The checked-in Phase 1 manifest is intentionally BOM-prefixed by PowerShell."""

    registry = ModelRegistry(PROJECT_ROOT / "models" / "MODEL_MANIFEST.json", PROJECT_ROOT / "models")
    artifact = registry.require_verified("aasist_l_checkpoint")
    assert artifact.path.name == "AASIST-L-B0.pth"
