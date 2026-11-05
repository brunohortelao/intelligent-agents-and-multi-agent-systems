from agents.llm import invoke_schema
from agents.schemas import SecondOpinionJudgement
from agents.text import num, probs_text
from tools.scores import distribution_features


def second_opinion_messages(primary: dict, second: dict) -> tuple[str, str]:
    system = (
        "És o agente de segunda opinião do SkinGuard AI. Comparas dois classificadores já treinados. "
        "Não vês a imagem. agree=true apenas se a decisão binária de melanoma (P(mel) >= 0.5) for a mesma "
        "nos dois modelos. agree=false se um disser mel e o outro other. "
        "A razão tem de citar os dois P(mel). Não inventes probabilidades."
    )
    human = "\n".join(
        [
            f"P(mel) principal: {num(primary['p_mel'])}. Decisão: {primary['binary_call']}.",
            f"P(mel) segundo: {num(second['p_mel'])}. Decisão: {second['binary_call']}.",
            f"Distribuição principal: {probs_text(primary['probs'])}.",
            f"Distribuição segundo: {probs_text(second['probs'])}.",
        ]
    )
    return system, human


def run_second_opinion_agent(llm, primary_probs: dict[str, float], second_probs: dict[str, float]) -> dict:
    primary = distribution_features(primary_probs)
    second = distribution_features(second_probs)
    system, human = second_opinion_messages(primary, second)
    judgement = invoke_schema(llm, SecondOpinionJudgement, system, human)
    return {
        "agree": judgement.agree,
        "reason": judgement.reason,
        "p_mel_primary": primary["p_mel"],
        "p_mel_second": second["p_mel"],
        "binary_primary": primary["binary_call"],
        "binary_second": second["binary_call"],
        "tool_agree": primary["binary_call"] == second["binary_call"],
        "probs_second": second["probs"],
    }
