from dataclasses import dataclass

from data.records import CaseRecord
from eval.metrics import Outcome, referral_for_targets, summarize
from tools.quality import is_poor
from tools.scores import confidence


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    target_sensitivity: float
    reached: bool
    policy_summary: dict
    referral_for_sensitivity: dict
    curve: list[dict]


def threshold_grid(step: float) -> list[float]:
    if step <= 0:
        raise ValueError("threshold_step tem de ser positivo.")
    count = int(round((0.99 - 0.5) / step))
    return [round(0.5 + index * step, 4) for index in range(count + 1)]


def outcomes_for_threshold(
    records: list[CaseRecord], threshold: float, quality_thresholds: dict
) -> list[Outcome]:
    outcomes = []
    for record in records:
        poor = is_poor(record.sharpness, record.brightness, record.contrast, quality_thresholds)
        accepted = (not poor) and confidence(record.p_mel) >= threshold
        outcomes.append(
            Outcome(
                y_true=record.y_mel,
                y_pred=1 if record.p_mel >= 0.5 else 0,
                accepted=accepted,
                p_mel=record.p_mel,
            )
        )
    return outcomes


def threshold_curve(
    records: list[CaseRecord], quality_thresholds: dict, step: float
) -> list[dict]:
    curve = []
    for threshold in threshold_grid(step):
        summary = summarize(outcomes_for_threshold(records, threshold, quality_thresholds))
        summary["threshold"] = threshold
        curve.append(summary)
    return curve


def choose_operating_point(curve: list[dict], target: float) -> dict:
    feasible = [
        point
        for point in curve
        if point["system_sensitivity"] is not None and point["system_sensitivity"] >= target
    ]
    if feasible:
        chosen = max(feasible, key=lambda point: (point["coverage"] or -1, -point["threshold"]))
        chosen = dict(chosen)
        chosen["reached"] = True
        return chosen
    ranked = sorted(
        curve,
        key=lambda point: (point["system_sensitivity"] or -1, point["coverage"] or -1),
        reverse=True,
    )
    chosen = dict(ranked[0])
    chosen["reached"] = False
    return chosen


def fit_threshold(
    records: list[CaseRecord],
    quality_thresholds: dict,
    target_sensitivity: float,
    step: float,
    sensitivity_targets: list[float],
) -> ThresholdChoice:
    if not records:
        raise ValueError("Não há casos para escolher o limiar.")
    curve = threshold_curve(records, quality_thresholds, step)
    chosen = choose_operating_point(curve, target_sensitivity)
    return ThresholdChoice(
        threshold=float(chosen["threshold"]),
        target_sensitivity=target_sensitivity,
        reached=bool(chosen["reached"]),
        policy_summary=chosen,
        referral_for_sensitivity=referral_for_targets(curve, sensitivity_targets),
        curve=curve,
    )


def baseline_rows(
    records: list[CaseRecord], threshold: float, quality_thresholds: dict
) -> list[dict]:
    rows = []
    for record, outcome in zip(
        records, outcomes_for_threshold(records, threshold, quality_thresholds)
    ):
        poor = is_poor(record.sharpness, record.brightness, record.contrast, quality_thresholds)
        rows.append(
            {
                "image_id": record.image_id,
                "lesion_id": record.lesion_id,
                "dx": record.dx,
                "p_mel": record.p_mel,
                "confidence": confidence(record.p_mel),
                "quality_poor": poor,
                "threshold": threshold,
                "decision": "accept" if outcome.accepted else "refer",
                "model_prediction": "mel" if outcome.y_pred == 1 else "other",
                "y_true": outcome.y_true,
                "y_pred": outcome.y_pred,
                "accepted": outcome.accepted,
            }
        )
    return rows

