from agents.llm import invoke_schema
from agents.schemas import QualityJudgement
from agents.text import num
from tools.quality import is_poor


def quality_messages(case: dict) -> tuple[str, str]:
    limits = case["thresholds"]
    system = (
        "És o agente de qualidade de imagem do SkinGuard AI. Não vês a imagem. "
        "Recebes a nitidez (variância do Laplaciano), o brilho médio e o contraste (desvio padrão), "
        "e os limiares da ferramenta. "
        "usable=false quando algum valor viola o limiar. usable=true só quando todos estão dentro. "
        "A razão tem de citar o valor medido e o limiar correspondente. Não inventes medições."
    )
    human = "\n".join(
        [
            f"Nitidez: {num(case['sharpness'])}. Mínimo: {num(limits['sharpness_min'])}.",
            (
                f"Brilho: {num(case['brightness'])}. "
                f"Intervalo: {num(limits['brightness_min'])} a {num(limits['brightness_max'])}."
            ),
            f"Contraste: {num(case['contrast'])}. Mínimo: {num(limits['contrast_min'])}.",
        ]
    )
    return system, human


def run_quality_agent(llm, case: dict) -> dict:
    system, human = quality_messages(case)
    judgement = invoke_schema(llm, QualityJudgement, system, human)
    limits = case["thresholds"]
    return {
        "usable": judgement.usable,
        "reason": judgement.reason,
        "sharpness": case["sharpness"],
        "brightness": case["brightness"],
        "contrast": case["contrast"],
        "tool_poor": is_poor(case["sharpness"], case["brightness"], case["contrast"], limits),
    }
