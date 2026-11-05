import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baseline.threshold import baseline_rows, fit_threshold  # noqa: E402
from eval.metrics import Outcome, format_summary, summarize  # noqa: E402
from files import write_json, write_jsonl  # noqa: E402
from pipeline import locate, prepare  # noqa: E402
from settings import load_settings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Limiar fixo no HAM10000, sem agente.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    settings = load_settings(args.config)
    paths = locate(settings)
    prepared = prepare(settings, paths["metadata"], paths["images"], paths["cache"])
    choice = fit_threshold(
        prepared.policy_records,
        settings["quality"],
        float(settings["baseline"]["target_sensitivity"]),
        float(settings["baseline"]["threshold_step"]),
        [float(value) for value in settings["evaluation"]["sensitivity_targets"]],
    )
    rows = baseline_rows(prepared.report_records, choice.threshold, settings["quality"])
    outcomes = [
        Outcome(row["y_true"], row["y_pred"], row["accepted"], row["p_mel"]) for row in rows
    ]
    summary = summarize(outcomes)
    summary["threshold"] = choice.threshold
    summary["threshold_reached_on_policy"] = choice.reached
    results = paths["results"]
    write_json(results / "split_report.json", prepared.split_report)
    write_json(
        results / "baseline_threshold.json",
        {
            "threshold": choice.threshold,
            "target_sensitivity": choice.target_sensitivity,
            "reached_on_policy": choice.reached,
            "policy_summary": choice.policy_summary,
            "referral_for_sensitivity": choice.referral_for_sensitivity,
            "curve": choice.curve,
        },
    )
    write_jsonl(results / "baseline_cases.jsonl", rows)
    write_json(results / "baseline_metrics.json", summary)
    print(f"Limiar escolhido na partição de política: {choice.threshold:.2f}")
    print(format_summary("Baseline no conjunto de relatório", summary))
    print(f"Resultados em {results}")


if __name__ == "__main__":
    main()
