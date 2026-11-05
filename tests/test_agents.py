import pytest

from agents.case import to_agent_case
from agents.coordinator import build_report, final_decision_messages, first_decision_messages
from agents.graph import AgentFns, build_graph, run_case
from agents.llm import invoke_schema
from agents.quality import quality_messages
from agents.schemas import AgentOutputError, QualityJudgement
from agents.second_opinion import second_opinion_messages
from data.records import CaseRecord
from tools.scores import distribution_features


SETTINGS = {
    "quality": {
        "sharpness_min": 80.0,
        "brightness_min": 40.0,
        "brightness_max": 220.0,
        "contrast_min": 20.0,
    },
    "uncertainty": {"margin_min": 0.25, "entropy_max": 1.2},
}


def _case() -> dict:
    record = CaseRecord(
        image_id="ISIC_0001",
        lesion_id="LESIONSECRET",
        dx="zzlabel",
        probs_primary={"mel": 0.42, "nv": 0.48, "bcc": 0.02, "bkl": 0.02, "akiec": 0.02, "df": 0.02, "vasc": 0.02},
        sharpness=12.5,
        brightness=10.0,
        contrast=5.0,
    )
    return to_agent_case(record, SETTINGS)


def test_agent_case_and_prompts_hide_the_ground_truth():
    case = _case()
    assert "dx" not in case
    assert "LESIONSECRET" not in str(case)
    assert "zzlabel" not in str(case)
    for builder in (quality_messages,):
        system, human = builder(case)
        assert "zzlabel" not in system + human
        assert "12.500000" in human
    quality = {"usable": False, "reason": "nitidez baixa", "sharpness": 12.5, "brightness": 10.0, "contrast": 5.0, "tool_poor": True}
    uncertainty = {"reliable": False, "reason": "margem baixa", "entropy": case["entropy"], "margin": case["margin"]}
    _, first_human = first_decision_messages(case, quality, uncertainty)
    assert "zzlabel" not in first_human
    assert "P(mel) segundo" not in first_human
    primary = distribution_features(case["probs"])
    second = distribution_features({"mel": 0.8, "nv": 0.2, "bcc": 0, "bkl": 0, "akiec": 0, "df": 0, "vasc": 0})
    _, second_human = second_opinion_messages(primary, second)
    assert "0.420000" in second_human
    assert "0.800000" in second_human


def _fns(calls: list[str], final_decision: str = "abstain", first_decision: str = "second_opinion") -> AgentFns:
    def quality(state):
        calls.append("quality")
        return {"usable": True, "reason": "ok", "sharpness": 100, "brightness": 100, "contrast": 40, "tool_poor": False}

    def uncertainty(state):
        calls.append("uncertainty")
        reliable = first_decision == "accept"
        return {"reliable": reliable, "reason": "teste", "entropy": 0.1, "margin": 0.8, "p_mel": state["case"]["p_mel"]}

    def second(state):
        calls.append("second")
        return {
            "agree": False,
            "reason": "discordam",
            "p_mel_primary": 0.42,
            "p_mel_second": 0.8,
            "tool_agree": False,
            "probs_second": {"mel": 0.8},
        }

    def coordinate_first(state):
        calls.append("coordinate")
        return {"decision": first_decision, "rationale": "primeira passagem", "coerced": False}

    def coordinate_final(state):
        calls.append("coordinate_final")
        return {"decision": final_decision, "rationale": "fecho", "coerced": False}

    return AgentFns(quality, uncertainty, second, coordinate_first, coordinate_final)


def _clear_case() -> dict:
    return {"image_id": "ISIC_9", "p_mel": 0.91, "confidence": 0.91, "binary_call": "mel"}


def test_graph_accepts_without_second_opinion():
    calls: list[str] = []
    report = run_case(build_graph(_fns(calls, first_decision="accept")), _clear_case())
    assert report["decision"] == "accept"
    assert report["accepted_prediction"] == "mel"
    assert report["extra_model_calls"] == 0
    assert "second" not in calls
    assert report["agents_used"] == ["quality", "uncertainty", "coordinator"]


def test_graph_escalates_once_and_can_abstain():
    calls: list[str] = []
    report = run_case(build_graph(_fns(calls)), _clear_case())
    assert calls.count("second") == 1
    assert calls.count("coordinate_final") == 1
    assert report["decision"] == "abstain"
    assert report["accepted_prediction"] is None
    assert report["extra_model_calls"] == 1
    assert report["tools_used"][-1] == "second_classifier"


def test_graph_coerces_a_second_escalation_into_referral():
    calls: list[str] = []
    report = run_case(build_graph(_fns(calls, final_decision="second_opinion")), _clear_case())
    assert report["decision"] == "abstain"
    assert report["coerced"] is True


def test_run_case_rejects_ground_truth_before_the_graph():
    calls: list[str] = []
    case = _clear_case()
    case["dx"] = "mel"
    with pytest.raises(RuntimeError, match="diagnóstico"):
        run_case(build_graph(_fns(calls)), case)
    assert calls == []


def test_report_prediction_comes_from_the_probability_not_from_text():
    decision = {"decision": "accept", "rationale": "aceitou", "coerced": False}
    case = {"image_id": "ISIC_2", "p_mel": 0.2, "confidence": 0.8, "binary_call": "other"}
    report = build_report(case, decision, {"usable": True}, {"reliable": True}, None)
    assert report["accepted_prediction"] == "other"
    assert report["model_prediction"] == "other"


def test_invoke_schema_wraps_connection_errors():
    class Offline:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            raise RuntimeError("connection refused")

    with pytest.raises(AgentOutputError, match="Ollama"):
        invoke_schema(Offline(), QualityJudgement, "sistema", "pedido")


def test_invoke_schema_validates_a_dict():
    class Fake:
        def with_structured_output(self, schema):
            self.schema = schema
            return self

        def invoke(self, messages):
            assert messages[1].content == "pedido"
            return {"usable": False, "reason": "nitidez 12 abaixo de 80"}

    judgement = invoke_schema(Fake(), QualityJudgement, "sistema", "pedido")
    assert judgement.usable is False


def test_final_prompt_cites_both_probabilities():
    case = _case()
    quality = {"usable": True, "reason": "ok", "sharpness": 100, "brightness": 100, "contrast": 40, "tool_poor": False}
    uncertainty = {"reliable": False, "reason": "margem", "entropy": 1.4, "margin": 0.06}
    second = {
        "agree": False,
        "tool_agree": False,
        "reason": "modelos diferentes",
        "p_mel_primary": 0.42,
        "p_mel_second": 0.81,
    }
    _, human = final_decision_messages(case, quality, uncertainty, second)
    assert "0.420000" in human
    assert "0.810000" in human
    assert "accept, abstain" in human
