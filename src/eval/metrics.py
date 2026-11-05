from dataclasses import dataclass


@dataclass(frozen=True)
class Outcome:
    y_true: int
    y_pred: int
    accepted: bool
    p_mel: float


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def coverage(outcomes: list[Outcome]) -> float | None:
    return _ratio(sum(item.accepted for item in outcomes), len(outcomes))


def referral_rate(outcomes: list[Outcome]) -> float | None:
    covered = coverage(outcomes)
    if covered is None:
        return None
    return 1.0 - covered


def sensitivity_accepted(outcomes: list[Outcome]) -> float | None:
    accepted_melanoma = [item for item in outcomes if item.accepted and item.y_true == 1]
    true_positive = sum(item.y_pred == 1 for item in accepted_melanoma)
    return _ratio(true_positive, len(accepted_melanoma))


def specificity_accepted(outcomes: list[Outcome]) -> float | None:
    accepted_other = [item for item in outcomes if item.accepted and item.y_true == 0]
    true_negative = sum(item.y_pred == 0 for item in accepted_other)
    return _ratio(true_negative, len(accepted_other))


def system_sensitivity(outcomes: list[Outcome]) -> float | None:
    """Melanomas aceites e previstos como melanoma, mais melanomas referenciados."""
    melanomas = [item for item in outcomes if item.y_true == 1]
    caught = [item for item in melanomas if (not item.accepted) or item.y_pred == 1]
    return _ratio(len(caught), len(melanomas))


def system_specificity(outcomes: list[Outcome]) -> float | None:
    """Não melanomas aceites e previstos como benignos. A referenciação conta como alarme."""
    others = [item for item in outcomes if item.y_true == 0]
    true_negative = sum(item.accepted and item.y_pred == 0 for item in others)
    return _ratio(true_negative, len(others))


def error_rate_accepted(outcomes: list[Outcome]) -> float | None:
    accepted = [item for item in outcomes if item.accepted]
    mistakes = sum(item.y_pred != item.y_true for item in accepted)
    return _ratio(mistakes, len(accepted))


def auroc(outcomes: list[Outcome]) -> float | None:
    labels = [item.y_true for item in outcomes]
    if len(set(labels)) < 2:
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, [item.p_mel for item in outcomes]))


def summarize(outcomes: list[Outcome]) -> dict:
    covered = coverage(outcomes)
    return {
        "n": len(outcomes),
        "n_melanoma": sum(item.y_true == 1 for item in outcomes),
        "n_accepted": sum(item.accepted for item in outcomes),
        "n_referred": sum(not item.accepted for item in outcomes),
        "coverage": covered,
        "referral_rate": None if covered is None else 1.0 - covered,
        "sensitivity_accepted": sensitivity_accepted(outcomes),
        "specificity_accepted": specificity_accepted(outcomes),
        "system_sensitivity": system_sensitivity(outcomes),
        "system_specificity": system_specificity(outcomes),
        "error_rate_accepted": error_rate_accepted(outcomes),
        "auroc": auroc(outcomes),
    }


def referral_for_targets(curve: list[dict], targets: list[float]) -> dict:
    """Menor taxa de referenciação, na curva já calculada, que atinge cada sensibilidade."""
    found = {}
    for target in targets:
        feasible = [
            point
            for point in curve
            if point.get("system_sensitivity") is not None and point["system_sensitivity"] >= target
        ]
        key = f"{target:.2f}"
        if not feasible:
            found[key] = {"reached": False, "referral_rate": None, "threshold": None, "coverage": None}
            continue
        best = max(feasible, key=lambda point: (point["coverage"] or -1, -point["threshold"]))
        found[key] = {
            "reached": True,
            "referral_rate": best["referral_rate"],
            "threshold": best["threshold"],
            "coverage": best["coverage"],
            "system_sensitivity": best["system_sensitivity"],
        }
    return found


def outcomes_from_reports(reports: list[dict]) -> list[Outcome]:
    outcomes = []
    for row in reports:
        outcomes.append(
            Outcome(
                y_true=int(row["dx"] == "mel"),
                y_pred=1 if row["model_prediction"] == "mel" else 0,
                accepted=bool(row["accepted"]),
                p_mel=float(row["p_mel"]),
            )
        )
    return outcomes


def agent_cost(reports: list[dict]) -> dict:
    latencies = [float(row["latency_ms"]) for row in reports if row.get("latency_ms") is not None]
    extra = [int(row.get("extra_model_calls", 0)) for row in reports]
    return {
        "mean_latency_ms": None if not latencies else sum(latencies) / len(latencies),
        "extra_model_calls": sum(extra),
        "mean_extra_model_calls": None if not extra else sum(extra) / len(extra),
        "n_second_opinion": sum(1 for row in reports if row.get("second_opinion")),
    }


def format_summary(title: str, summary: dict) -> str:
    keys = [
        "n",
        "n_melanoma",
        "n_accepted",
        "n_referred",
        "coverage",
        "referral_rate",
        "sensitivity_accepted",
        "specificity_accepted",
        "system_sensitivity",
        "system_specificity",
        "error_rate_accepted",
        "auroc",
    ]
    lines = [title]
    for key in keys:
        if key not in summary:
            continue
        value = summary[key]
        if isinstance(value, float):
            lines.append(f"  {key}: {value:.4f}")
        else:
            lines.append(f"  {key}: {value}")
    return "\n".join(lines)


def single_point_targets(summary: dict, targets: list[float]) -> dict:
    found = {}
    for target in targets:
        sensitivity = summary.get("system_sensitivity")
        key = f"{target:.2f}"
        reached = sensitivity is not None and sensitivity >= target
        found[key] = {
            "reached": reached,
            "referral_rate": summary.get("referral_rate"),
            "system_sensitivity": sensitivity,
        }
    return found
