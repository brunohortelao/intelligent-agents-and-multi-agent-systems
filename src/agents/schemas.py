from pydantic import BaseModel, Field
from typing import Literal


class QualityJudgement(BaseModel):
    usable: bool
    reason: str = Field(description="Cita o valor e o limiar que justificam a decisão.")


class UncertaintyJudgement(BaseModel):
    reliable: bool
    reason: str = Field(description="Cita a entropia e a margem recebidas.")


class SecondOpinionJudgement(BaseModel):
    agree: bool
    reason: str = Field(description="Cita o P(mel) dos dois classificadores.")


class FirstDecision(BaseModel):
    decision: Literal["accept", "second_opinion", "abstain"]
    rationale: str


class FinalDecision(BaseModel):
    decision: Literal["accept", "abstain"]
    rationale: str


class AgentOutputError(RuntimeError):
    pass
