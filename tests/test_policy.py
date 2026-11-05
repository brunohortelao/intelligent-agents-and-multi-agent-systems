import numpy as np
import pytest
from PIL import Image

from baseline.threshold import fit_threshold, outcomes_for_threshold
from data.records import CaseRecord
from eval.metrics import Outcome, summarize
from eval.sample import stratified_records
from tools.quality import is_poor, measure_quality
from tools.scores import CLASS_ORDER, confidence, entropy, melanoma_probability


QUALITY = {
    "sharpness_min": 80.0,
    "brightness_min": 40.0,
    "brightness_max": 220.0,
    "contrast_min": 20.0,
}


def _probs(p_mel: float) -> dict[str, float]:
    rest = (1.0 - p_mel) / (len(CLASS_ORDER) - 1)
    return {label: (p_mel if label == "mel" else rest) for label in CLASS_ORDER}


def _record(image_id: str, dx: str, p_mel: float, sharpness: float = 200.0) -> CaseRecord:
    return CaseRecord(
        image_id=image_id,
        lesion_id=image_id,
        dx=dx,
        probs_primary=_probs(p_mel),
        sharpness=sharpness,
        brightness=120.0,
        contrast=40.0,
    )


def test_melanoma_probability_entropy_and_confidence():
    peaked = _probs(0.94)
    flat = {label: 1 / 7 for label in CLASS_ORDER}
    assert melanoma_probability(peaked) == pytest.approx(0.94)
    assert confidence(0.2) == pytest.approx(0.8)
    assert entropy(peaked) < entropy(flat)


def test_quality_flags_flat_and_keeps_a_checkerboard():
    flat = Image.new("RGB", (32, 32), color=(128, 128, 128))
    flat_metrics = measure_quality(flat)
    assert is_poor(flat_metrics["sharpness"], flat_metrics["brightness"], flat_metrics["contrast"], QUALITY)

    board = np.zeros((32, 32), dtype=np.uint8)
    board[::2, ::2] = 255
    board[1::2, 1::2] = 255
    sharp = Image.fromarray(np.stack([board, board, board], axis=-1))
    sharp_metrics = measure_quality(sharp)
    assert not is_poor(sharp_metrics["sharpness"], sharp_metrics["brightness"], sharp_metrics["contrast"], QUALITY)


def test_fixed_threshold_refers_the_uncertain_melanoma_and_poor_images():
    records = [
        _record("m95", "mel", 0.95),
        _record("m85", "mel", 0.85),
        _record("m70", "mel", 0.70),
        _record("m40", "mel", 0.40),
        _record("b05", "nv", 0.05),
        _record("b10", "nv", 0.10),
        _record("b20", "nv", 0.20),
        _record("b40", "nv", 0.40),
    ]
    choice = fit_threshold(records, QUALITY, target_sensitivity=0.95, step=0.01, sensitivity_targets=[0.9, 0.95])
    assert choice.reached
    assert choice.threshold == pytest.approx(0.61)
    assert choice.referral_for_sensitivity["0.95"]["reached"]
    accepted = {
        row.image_id
        for row, outcome in zip(records, outcomes_for_threshold(records, choice.threshold, QUALITY))
        if outcome.accepted
    }
    assert "m40" not in accepted
    assert "m70" in accepted

    poor = [_record("dark", "nv", 0.01, sharpness=0.0)]
    outcome = outcomes_for_threshold(poor, 0.5, QUALITY)[0]
    assert outcome.accepted is False


def test_summarize_counts_a_referred_melanoma_as_caught():
    outcomes = [
        Outcome(y_true=1, y_pred=1, accepted=True, p_mel=0.9),
        Outcome(y_true=1, y_pred=0, accepted=False, p_mel=0.4),
        Outcome(y_true=0, y_pred=0, accepted=True, p_mel=0.1),
    ]
    summary = summarize(outcomes)
    assert summary["system_sensitivity"] == pytest.approx(1.0)
    assert summary["sensitivity_accepted"] == pytest.approx(1.0)
    assert summary["coverage"] == pytest.approx(2 / 3)
    assert summary["error_rate_accepted"] == pytest.approx(0.0)
    assert summary["auroc"] is not None


def test_stratified_sample_keeps_each_band():
    records = []
    for index in range(10):
        records.append(_record(f"mh{index:02d}", "mel", 0.9))
        records.append(_record(f"ml{index:02d}", "mel", 0.6))
        records.append(_record(f"oh{index:02d}", "nv", 0.1))
        records.append(_record(f"ol{index:02d}", "nv", 0.4))
    sample = stratified_records(records, limit=8, seed=3)
    labels = {(record.dx, "high" if confidence(record.p_mel) >= 0.8 else "low") for record in sample}
    assert labels == {("mel", "high"), ("mel", "low"), ("nv", "high"), ("nv", "low")}
    assert len(sample) == 8
