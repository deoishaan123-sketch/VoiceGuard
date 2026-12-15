import numpy as np

from gain_augmentation import apply_random_gain


def test_shape_dtype_and_range():
    x = np.linspace(-1.0, 1.0, 64600, dtype=np.float32)
    y, gain = apply_random_gain(
        x, np.random.default_rng(1234), 0.5, 1.5
    )

    assert y.shape == (64600,)
    assert y.dtype == np.float32
    assert 0.5 <= gain <= 1.5
    assert np.max(y) <= 1.0
    assert np.min(y) >= -1.0


def test_seeded_determinism():
    x = np.linspace(-0.8, 0.8, 64600, dtype=np.float32)

    y1, g1 = apply_random_gain(
        x, np.random.default_rng(1234), 0.5, 1.5
    )
    y2, g2 = apply_random_gain(
        x, np.random.default_rng(1234), 0.5, 1.5
    )

    assert g1 == g2
    assert np.array_equal(y1, y2)


def test_different_seed_can_change_gain():
    x = np.ones(64600, dtype=np.float32)

    _, g1 = apply_random_gain(
        x, np.random.default_rng(1), 0.5, 1.5
    )
    _, g2 = apply_random_gain(
        x, np.random.default_rng(2), 0.5, 1.5
    )

    assert g1 != g2


def test_clipping_is_safe():
    x = np.ones(64600, dtype=np.float32)
    y, gain = apply_random_gain(
        x, np.random.default_rng(1234), 1.5, 1.5
    )

    assert gain == 1.5
    assert np.max(y) == 1.0
    assert np.min(y) == 1.0
