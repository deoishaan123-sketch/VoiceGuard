import numpy as np
import pytest

from tests.phase3d_padding_experiment import WINDOW_SAMPLES, zero_pad_short_voiced_audio


def test_zero_padding_has_fixed_length_and_never_repeats_source_audio() -> None:
    source = np.array([0.25, -0.5, 0.75, -1.0], dtype=np.float32)

    padded = zero_pad_short_voiced_audio(source)

    assert padded.dtype == np.float32
    assert padded.size == WINDOW_SAMPLES
    assert np.array_equal(padded[: source.size], source)
    assert np.count_nonzero(padded[source.size :]) == 0
    assert not np.array_equal(padded[source.size : source.size * 2], source)


def test_zero_padding_rejects_native_length_audio() -> None:
    with pytest.raises(ValueError, match="shorter"):
        zero_pad_short_voiced_audio(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
