from data.records import CaseRecord
from tools.scores import distribution_features


def to_agent_case(record: CaseRecord, settings: dict) -> dict:
    features = distribution_features(record.probs_primary)
    payload = {
        "image_id": record.image_id,
        "sharpness": record.sharpness,
        "brightness": record.brightness,
        "contrast": record.contrast,
        "thresholds": {
            "sharpness_min": settings["quality"]["sharpness_min"],
            "brightness_min": settings["quality"]["brightness_min"],
            "brightness_max": settings["quality"]["brightness_max"],
            "contrast_min": settings["quality"]["contrast_min"],
            "margin_min": settings["uncertainty"]["margin_min"],
            "entropy_max": settings["uncertainty"]["entropy_max"],
        },
        **features,
    }
    if "dx" in payload or "lesion_id" in payload:
        raise RuntimeError("O caso do agente inclui o diagnóstico ou a lesão.")
    return payload
