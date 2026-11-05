def num(value: float) -> str:
    return f"{float(value):.6f}"


def probs_text(probs: dict[str, float]) -> str:
    return ", ".join(f"{key}={num(value)}" for key, value in probs.items())
