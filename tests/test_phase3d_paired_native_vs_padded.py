from types import SimpleNamespace

import numpy as np

from tests.phase3d_paired_native_vs_padded import (
    WINDOW_SAMPLES,
    build_paired_record,
    zero_pad_short_voiced_audio,
)


def test_zero_padding_is_fixed_length_and_does_not_repeat_source() -> None:
    source = np.array([0.125, -0.25, 0.5, -0.75], dtype=np.float32)

    padded = zero_pad_short_voiced_audio(source)

    assert padded.size == WINDOW_SAMPLES
    assert padded.dtype == np.float32
    assert np.array_equal(padded[: source.size], source)
    assert np.count_nonzero(padded[source.size :]) == 0
    assert not np.array_equal(padded[source.size : source.size * 2], source)


def test_paired_record_keeps_one_item_id_and_calculates_deltas() -> None:
    padded = SimpleNamespace(
        spoof_probability=0.75,
        raw_logits=[1.0, -1.0],
        execution_device="cuda:0",
        inference_precision="fp16_autocast",
        model_sha256="checkpoint-hash",
    )
    reference = SimpleNamespace(spoof_probability=0.25, raw_logits=[-1.0, 1.0])

    record = build_paired_record(
        item_id="LA_D_1234567",
        label="spoof",
        voiced_samples=32_300,
        padded_output=padded,
        reference_output=reference,
    )

    assert record["item_id"] == "LA_D_1234567"
    assert record["padded_item_id"] == record["reference_item_id"] == record["item_id"]
    assert record["padded_input_samples"] == WINDOW_SAMPLES
    assert record["padded_minus_reference_delta"] == 0.5
    assert record["absolute_score_delta"] == 0.5
