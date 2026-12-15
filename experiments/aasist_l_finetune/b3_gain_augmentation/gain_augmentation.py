from __future__ import annotations

import numpy as np


def apply_random_gain(
    waveform: np.ndarray,
    rng: np.random.Generator,
    min_gain: float = 0.5,
    max_gain: float = 1.5,
) -> tuple[np.ndarray, float]:
    """Apply seeded random gain without post-gain normalization."""
    if waveform.ndim != 1:
        raise ValueError("waveform must be 1-D")
    if min_gain <= 0 or max_gain < min_gain:
        raise ValueError("invalid gain range")

    gain = float(rng.uniform(min_gain, max_gain))
    augmented = np.asarray(waveform, dtype=np.float32) * gain
    augmented = np.clip(augmented, -1.0, 1.0)

    return augmented.astype(np.float32, copy=False), gain
