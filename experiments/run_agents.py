import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents.case import to_agent_case  # noqa: E402
from agents.graph import build_graph, make_llm_agents, run_case  # noqa: E402
from agents.llm import make_llm  # noqa: E402
from baseline.threshold import fit_threshold, outcomes_for_threshold  # noqa: E402
from data.dataset import index_images  # noqa: E402
from eval.metrics import (  # noqa: E402
    agent_cost,
    format_summary,
    outcomes_from_reports,
    single_point_targets,
    summarize,
)
from eval.sample import stratified_records  # noqa: E402
from files import append_jsonl, read_jsonl, write_json  # noqa: E402
from pipeline import locate, prepare  # noqa: E402
from settings import load_settings  # noqa: E402
from tools.cache import save_cache  # noqa: E402


class CachedSecondOpinion:
    """Corre o EfficientNet publicado só quando o coordenador escala, e guarda o resultado."""

    def __init__(self, settings: dict, cache: dict, cache_path: Path, image_index: dict[str, Path]):
        self.settings = settings
        self.cache = cache
        self.cache_path = cache_path
        self.image_index = image_index
        self.model = None

    def __call__(self, image_id: str) -> dict[str, float]:
        existing = self.cache["cases"].get(image_id, {}).get("probs_second")
        if existing:
            return existing
        path = self.image_index.get(image_id)
        if path is None:
            raise FileNotFoundError(
                f"A imagem {image_id} não está em disco. Sem ela o segundo modelo não corre."
            )
        if self.model is None:
            from tools.classifiers import SecondClassifier

            self.model = SecondClassifier(self.settings["models"]["second"])
            print(f"Segunda opinião em inferência no dispositivo {self.model.device}.", flush=True)
        probabilities = self.model.predict_path(path)
        self.cache["cases"].setdefault(image_id, {})["probs_second"] = probabilities
        save_cache(self.cache_path, self.cache)
        return probabilities


def main() -> None:
    parser = argparse.ArgumentParser(description="Corre o sistema de agentes no mesmo conjunto de teste.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Substitui agents.sample_size.")
    parser.add_argument("--fresh", action="store_true", help="Apaga o JSONL anterior e recomeça.")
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
    limit = args.limit if args.limit is not None else settings["agents"].get("sample_size")
    sample = stratified_records(prepared.report_records, None if limit is None else int(limit), int(settings["seed"]))
    results = paths["results"]
    jsonl_path = results / "agent_cases.jsonl"
    if args.fresh and jsonl_path.exists():
        jsonl_path.unlink()
    done = {row["image_id"] for row in read_jsonl(jsonl_path)}
    pending = [record for record in sample if record.image_id not in done]
    print(f"Amostra: {len(sample)} casos. Já registados: {len(sample) - len(pending)}.")

    if pending:
        llm = make_llm(settings)
        scorer = CachedSecondOpinion(settings, prepared.cache, paths["cache"], index_images(paths["images"]))
        app = build_graph(make_llm_agents(llm, scorer))
        for index, record in enumerate(pending, start=1):
            started = time.perf_counter()
            report = run_case(app, to_agent_case(record, settings))
            report["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            report["dx"] = record.dx
            report["lesion_id"] = record.lesion_id
            report["primary_model"] = settings["models"]["primary"]
            report["second_model"] = settings["models"]["second"] if report["second_opinion"] else None
            append_jsonl(jsonl_path, report)
            print(
                f"[{index}/{len(pending)}] {record.image_id} {report['decision']} "
                f"extra={report['extra_model_calls']}",
                flush=True,
            )

    by_id = {row["image_id"]: row for row in read_jsonl(jsonl_path)}
    reports = [by_id[record.image_id] for record in sample if record.image_id in by_id]
    sample_by_id = {record.image_id: record for record in sample}
    evaluated_records = [sample_by_id[row["image_id"]] for row in reports]
    agent_summary = summarize(outcomes_from_reports(reports))
    agent_summary["targets"] = single_point_targets(
        agent_summary, [float(value) for value in settings["evaluation"]["sensitivity_targets"]]
    )
    cost = agent_cost(reports)
    baseline_summary = summarize(
        outcomes_for_threshold(evaluated_records, choice.threshold, settings["quality"])
    )
    baseline_summary["threshold"] = choice.threshold
    write_json(results / "split_report.json", prepared.split_report)
    write_json(results / "agent_metrics.json", {**agent_summary, "cost": cost, "complete": len(reports) == len(sample)})
    write_json(
        results / "comparison.json",
        {
            "n_cases": len(reports),
            "complete": len(reports) == len(sample),
            "threshold": choice.threshold,
            "baseline": baseline_summary,
            "agents": agent_summary,
            "agent_cost": cost,
        },
    )
    print(format_summary("Baseline nos mesmos casos", baseline_summary))
    print(format_summary("Agentes nos mesmos casos", agent_summary))
    print(
        "Custo dos agentes: "
        f"{cost['extra_model_calls']} chamadas extra ao segundo modelo, "
        f"latência média {cost['mean_latency_ms']} ms."
    )
    print(f"Comparação em {results / 'comparison.json'}")


if __name__ == "__main__":
    main()
