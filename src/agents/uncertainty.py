from agents.llm import invoke_schema
from agents.schemas import UncertaintyJudgement
from agents.text import num, probs_text


def uncertainty_messages(case: dict) -> tuple[str, str]:
    limits = case["thresholds"]
    system = (
        "És o agente de incerteza do SkinGuard AI. Não vês a imagem e não recalculas contas. "
        "Recebes a distribuição do classificador principal, a entropia e a margem entre as duas classes mais prováveis. "
        "reliable=false quando a margem é inferior ao limiar ou a entropia é superior ao limiar. "
        "Caso contrário reliable=true. A razão tem de citar a entropia e a margem recebidas. Não inventes valores."
    )
    human = "\n".join(
        [
            f"P(mel): {num(case['p_mel'])}.",
            f"Entropia: {num(case['entropy'])}. Máximo para fiável: {num(limits['entropy_max'])}.",
            f"Margem top1-top2: {num(case['margin'])}. Mínimo para fiável: {num(limits['margin_min'])}.",
            f"Top1: {case['top1_label']} ({num(case['top1_prob'])}).",
            f"Top2: {case['top2_label']} ({num(case['top2_prob'])}).",
            f"Distribuição: {probs_text(case['probs'])}.",
        ]
    )
    return system, human


def run_uncertainty_agent(llm, case: dict) -> dict:
    system, human = uncertainty_messages(case)
    judgement = invoke_schema(llm, UncertaintyJudgement, system, human)
    return {
        "reliable": judgement.reliable,
        "reason": judgement.reason,
        "entropy": case["entropy"],
        "margin": case["margin"],
        "p_mel": case["p_mel"],
        "top1_label": case["top1_label"],
        "top2_label": case["top2_label"],
    }
