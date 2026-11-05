import math

CLASS_ORDER = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
MELANOMA_KEYS = {"mel", "melanoma"}


def as_distribution(probs: dict[str, float]) -> dict[str, float]:
    cleaned = {str(key).strip().lower(): float(value) for key, value in probs.items()}
    if any(value < 0 for value in cleaned.values()):
        raise ValueError("As probabilidades não podem ser negativas.")
    total = sum(cleaned.values())
    if total <= 0:
        raise ValueError("A distribuição de probabilidades está vazia.")
    return {key: value / total for key, value in cleaned.items()}


def order_probs(probs: dict[str, float]) -> dict[str, float]:
    distribution = as_distribution(probs)
    unknown = [key for key in distribution if key not in CLASS_ORDER]
    keys = [key for key in CLASS_ORDER if key in distribution] + unknown
    return {key: distribution[key] for key in keys}


def melanoma_probability(probs: dict[str, float]) -> float:
    distribution = as_distribution(probs)
    for key in MELANOMA_KEYS:
        if key in distribution:
            return distribution[key]
    raise KeyError("A distribuição não tem a classe mel.")


def confidence(p_mel: float) -> float:
    probability = float(p_mel)
    if not 0 <= probability <= 1:
        raise ValueError("P(mel) tem de estar entre 0 e 1.")
    return max(probability, 1.0 - probability)


def entropy(probs: dict[str, float]) -> float:
    distribution = as_distribution(probs)
    total = 0.0
    for value in distribution.values():
        if value > 0:
            total -= value * math.log(value)
    return total


def margin(probs: dict[str, float]) -> float:
    ranking = sorted(as_distribution(probs).values(), reverse=True)
    if len(ranking) < 2:
        return ranking[0]
    return ranking[0] - ranking[1]


def distribution_features(probs: dict[str, float]) -> dict:
    distribution = order_probs(probs)
    ranking = sorted(distribution.items(), key=lambda item: item[1], reverse=True)
    top1_label, top1_prob = ranking[0]
    top2_label, top2_prob = ranking[1] if len(ranking) > 1 else (top1_label, 0.0)
    probability = melanoma_probability(distribution)
    return {
        "probs": distribution,
        "p_mel": probability,
        "confidence": confidence(probability),
        "entropy": entropy(distribution),
        "margin": top1_prob - top2_prob,
        "top1_label": top1_label,
        "top1_prob": top1_prob,
        "top2_label": top2_label,
        "top2_prob": top2_prob,
        "binary_call": "mel" if probability >= 0.5 else "other",
    }
