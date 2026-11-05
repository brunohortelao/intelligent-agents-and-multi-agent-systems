from agents.llm import invoke_schema
from agents.schemas import FinalDecision, FirstDecision
from agents.text import num


def _common_block(case: dict, quality: dict, uncertainty: dict) -> list[str]:
    return [
        f"P(mel) do classificador principal: {num(case['p_mel'])}.",
        f"Confiança max(P, 1-P): {num(case['confidence'])}.",
        f"Predição binária do classificador: {case['binary_call']}.",
        f"Qualidade usable={quality['usable']}. Razão: {quality['reason']}",
        (
            f"Nitidez {num(quality['sharpness'])}, brilho {num(quality['brightness'])}, "
            f"contraste {num(quality['contrast'])}. Ferramenta marcou qualidade má: {quality['tool_poor']}."
        ),
        f"Incerteza reliable={uncertainty['reliable']}. Razão: {uncertainty['reason']}",
        f"Entropia {num(uncertainty['entropy'])}, margem {num(uncertainty['margin'])}.",
    ]


def first_decision_messages(case: dict, quality: dict, uncertainty: dict) -> tuple[str, str]:
    system = (
        "És o agente coordenador do SkinGuard AI. Não vês a imagem. "
        "Decides accept, second_opinion ou abstain com base nos outros agentes. "
        "accept confia na predição do classificador principal. "
        "second_opinion pede o segundo modelo quando a incerteza não é fiável, a qualidade é má, "
        "ou os sinais não chegam para aceitar. "
        "abstain referencia o caso para revisão humana, sem predição aceite. "
        "Não inventes números, ferramentas nem uma segunda opinião que ainda não correu. "
        "A razão tem de citar valores recebidos."
    )
    human = "\n".join(
        _common_block(case, quality, uncertainty)
        + ["Nesta etapa ainda não há segunda opinião.", "Decisões permitidas: accept, second_opinion, abstain."]
    )
    return system, human


def final_decision_messages(case: dict, quality: dict, uncertainty: dict, second: dict) -> tuple[str, str]:
    system = (
        "És o agente coordenador do SkinGuard AI. A segunda opinião já correu. "
        "Não podes voltar a pedi-la. Decides apenas accept ou abstain. "
        "Se os modelos discordam na decisão de melanoma, ou a qualidade foi marcada como má, referencia o caso. "
        "Se concordam e a qualidade é utilizável, podes aceitar a predição do classificador principal. "
        "Não inventes probabilidades. A razão tem de citar os dois P(mel) e o parecer de qualidade."
    )
    human = "\n".join(
        _common_block(case, quality, uncertainty)
        + [
            f"Segunda opinião agree={second['agree']}. tool_agree={second['tool_agree']}.",
            f"P(mel) principal {num(second['p_mel_primary'])}, P(mel) segundo {num(second['p_mel_second'])}.",
            f"Razão da segunda opinião: {second['reason']}",
            "Decisões permitidas: accept, abstain.",
        ]
    )
    return system, human


def run_first_decision(llm, case: dict, quality: dict, uncertainty: dict) -> dict:
    system, human = first_decision_messages(case, quality, uncertainty)
    judgement = invoke_schema(llm, FirstDecision, system, human)
    return {"decision": judgement.decision, "rationale": judgement.rationale, "coerced": False}


def run_final_decision(llm, case: dict, quality: dict, uncertainty: dict, second: dict) -> dict:
    system, human = final_decision_messages(case, quality, uncertainty, second)
    judgement = invoke_schema(llm, FinalDecision, system, human)
    return {"decision": judgement.decision, "rationale": judgement.rationale, "coerced": False}


def build_report(case: dict, decision: dict, quality: dict, uncertainty: dict, second: dict | None) -> dict:
    accepted = decision["decision"] == "accept"
    tools = ["primary_classifier", "image_quality", "uncertainty"]
    agents = ["quality", "uncertainty", "coordinator"]
    if second is not None:
        tools.append("second_classifier")
        agents.insert(2, "second_opinion")
    return {
        "image_id": case["image_id"],
        "p_mel": case["p_mel"],
        "confidence": case["confidence"],
        "model_prediction": case["binary_call"],
        "decision": decision["decision"],
        "accepted_prediction": case["binary_call"] if accepted else None,
        "accepted": accepted,
        "agents_used": agents,
        "tools_used": tools,
        "rationale": decision["rationale"],
        "coerced": bool(decision.get("coerced", False)),
        "quality": quality,
        "uncertainty": uncertainty,
        "second_opinion": second,
        "extra_model_calls": 0 if second is None else 1,
    }
