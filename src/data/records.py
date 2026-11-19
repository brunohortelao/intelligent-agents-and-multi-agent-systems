from dataclasses import dataclass

from tools.scores import melanoma_probability


@dataclass(frozen=True)
class CaseRecord:
    image_id: str
    lesion_id: str
    dx: str
    probs_primary: dict[str, float]
    sharpness: float
    brightness: float
    contrast: float

    @property
    def p_mel(self) -> float:
        return melanoma_probability(self.probs_primary)

    @property
    def y_mel(self) -> int:
        return int(self.dx == "mel")
