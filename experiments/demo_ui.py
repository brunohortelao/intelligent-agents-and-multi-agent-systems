"""Página local para mostrar um caso do SkinGuard AI.

Não escreve em results/. O diagnóstico verdadeiro fica oculto até ser pedido.
"""

from __future__ import annotations

import json
import mimetypes
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from baseline.threshold import fit_threshold  # noqa: E402
from data.dataset import index_images  # noqa: E402
from eval.sample import stratified_records  # noqa: E402
from pipeline import locate, prepare  # noqa: E402
from settings import load_settings  # noqa: E402
from tools.quality import is_poor  # noqa: E402
from tools.scores import confidence  # noqa: E402

NAMES = {
    "akiec": "Queratose actínica",
    "bcc": "Carcinoma basocelular",
    "bkl": "Queratose benigna",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Nevo melanocítico",
    "vasc": "Lesão vascular",
}

PAGE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SkinGuard AI</title>
<style>
  :root { --navy: #1b3a4b; --teal: #1f6f6a; --paper: #f7f4ef; --ink: #1a1a1a; --line: #d9d3c8; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Calibri, "Segoe UI", sans-serif; background: var(--paper); color: var(--ink); }
  header { background: var(--navy); color: white; padding: 18px 28px; }
  header h1 { margin: 0; font-size: 28px; }
  header p { margin: 6px 0 0; font-size: 18px; }
  main { display: grid; grid-template-columns: 340px 1fr; gap: 22px; padding: 22px 28px 40px; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  img.photo { width: 100%; border-radius: 8px; background: white; border: 1px solid var(--line); }
  .card { background: white; border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; margin-bottom: 14px; }
  h2 { margin: 0 0 10px; color: var(--navy); font-size: 20px; }
  button, input { font: inherit; font-size: 18px; }
  button { background: var(--teal); color: white; border: 0; border-radius: 6px; padding: 8px 14px; cursor: pointer; }
  button.secondary { background: white; color: var(--navy); border: 1px solid var(--navy); }
  button:disabled { opacity: 0.55; cursor: wait; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
  input { border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; width: 180px; }
  .bar { display: grid; grid-template-columns: 150px 1fr 64px; gap: 8px; align-items: center; margin: 6px 0; font-size: 16px; }
  .track { background: #ece7df; height: 16px; border-radius: 8px; overflow: hidden; }
  .fill { height: 100%; background: var(--teal); }
  .fill.mel { background: var(--navy); }
  .decision { font-size: 22px; font-weight: 700; color: var(--navy); }
  .muted { color: #5c584f; font-size: 16px; }
  label { font-size: 16px; }
  .agent { border-top: 1px solid var(--line); padding-top: 8px; margin-top: 8px; }
  .hidden { display: none; }
</style>
</head>
<body>
<header>
  <h1>SkinGuard AI</h1>
  <p>Uma fotografia. O limiar decide na hora. Os quatro agentes só rodam quando você pedir.</p>
</header>
<main>
  <section>
    <div class="row">
      <button class="secondary" id="prev" type="button">Anterior</button>
      <button class="secondary" id="next" type="button">Próximo</button>
    </div>
    <div class="row">
      <input id="query" placeholder="ISIC_...">
      <button id="open" type="button">Abrir</button>
    </div>
    <img class="photo" id="photo" alt="Fotografia da lesão">
    <p class="muted" id="image-id"></p>
  </section>
  <section>
    <div class="card">
      <h2>Sete probabilidades</h2>
      <div id="probs"></div>
      <p id="call"></p>
    </div>
    <div class="card">
      <h2>Qualidade</h2>
      <p id="quality"></p>
    </div>
    <div class="card">
      <h2>Limiar fixo</h2>
      <p class="decision" id="threshold"></p>
      <p class="muted" id="threshold-detail"></p>
    </div>
    <div class="card">
      <h2>O que é a sensibilidade</h2>
      <p>A sensibilidade é a fração dos melanomas que o sistema apanhou. Se havia 23 melanomas e os 23 foram apanhados, a sensibilidade é 100%.</p>
      <p>Neste trabalho, um melanoma conta como apanhado em duas situações: o sistema aceitou o caso e disse melanoma, ou passou o caso para uma pessoa. Por isso a sensibilidade sobe quando quase tudo é referenciado.</p>
      <p>A cobertura diz a parte dos casos em que o sistema respondeu sozinho. As duas têm de ser lidas juntas. Nos 200 casos, os agentes ficam com 100% de sensibilidade e 5,5% de cobertura. O limiar fica com 95,7% de sensibilidade e 20% de cobertura.</p>
    </div>
    <div class="card">
      <h2>Quatro agentes</h2>
      <button id="run" type="button">Rodar os agentes neste caso</button>
      <p class="muted">Pode levar cerca de 30 segundos. Não grava o resultado dos 200 casos.</p>
      <div id="agents"></div>
    </div>
    <div class="card">
      <label><input type="checkbox" id="truth"> Mostrar o diagnóstico verdadeiro. O sistema não usa este valor.</label>
      <p class="decision hidden" id="truth-value"></p>
    </div>
  </section>
</main>
<script>
const state = { ids: [], index: 0, truth: "" };
const $ = (id) => document.getElementById(id);

async function loadSample() {
  const response = await fetch("/api/sample");
  const payload = await response.json();
  state.ids = payload.ids;
  await show(0);
}

async function show(index) {
  state.index = (index + state.ids.length) % state.ids.length;
  await openCase(state.ids[state.index]);
}

async function openCase(imageId) {
  $("agents").innerHTML = "";
  $("run").disabled = false;
  const response = await fetch("/api/case?image_id=" + encodeURIComponent(imageId));
  if (!response.ok) {
    $("threshold").textContent = "Caso não encontrado.";
    return;
  }
  const item = await response.json();
  $("photo").src = "/image/" + encodeURIComponent(item.image_id);
  $("image-id").textContent = item.image_id;
  $("query").value = item.image_id;
  $("probs").innerHTML = item.probs.map((row) => `
    <div class="bar">
      <span>${row.name}</span>
      <div class="track"><div class="fill ${row.code === "mel" ? "mel" : ""}" style="width:${Math.max(row.percent, 1)}%"></div></div>
      <strong>${row.percent.toFixed(1).replace(".", ",")}%</strong>
    </div>`).join("");
  $("call").textContent = item.binary_call === "mel"
    ? "P(mel) chega a 0,5. A classe do código é melanoma."
    : "P(mel) fica abaixo de 0,5. A classe do código é outra lesão.";
  $("quality").textContent = item.poor
    ? `Foto marcada como ruim. Nitidez ${fmt(item.sharpness)}, brilho ${fmt(item.brightness)}, contraste ${fmt(item.contrast)}.`
    : `Foto utilizável. Nitidez ${fmt(item.sharpness)}, brilho ${fmt(item.brightness)}, contraste ${fmt(item.contrast)}.`;
  $("threshold").textContent = item.threshold_accept ? "O limiar aceita a predição." : "O limiar passa o caso para uma pessoa.";
  $("threshold-detail").textContent = `Corte ${fmt(item.threshold)}. Confiança ${fmt(item.confidence)}.`;
  state.truth = item.truth_name;
  $("truth").checked = false;
  $("truth-value").classList.add("hidden");
}

function fmt(value) {
  return Number(value).toFixed(2).replace(".", ",");
}

$("prev").onclick = () => show(state.index - 1);
$("next").onclick = () => show(state.index + 1);
$("open").onclick = () => openCase($("query").value.trim());
$("truth").onchange = () => {
  $("truth-value").textContent = state.truth;
  $("truth-value").classList.toggle("hidden", !$("truth").checked);
};
$("run").onclick = async () => {
  $("run").disabled = true;
  $("agents").innerHTML = "<p>Os agentes estão lendo os números...</p>";
  const response = await fetch("/api/agents?image_id=" + encodeURIComponent($("query").value.trim()), { method: "POST" });
  const item = await response.json();
  if (!response.ok) {
    $("agents").innerHTML = "<p>" + item.error + "</p>";
    $("run").disabled = false;
    return;
  }
  const decision = item.decision === "accept" ? "Os agentes aceitam a predição." : "Os agentes passam o caso para uma pessoa.";
  const parts = [
    `<p class="decision">${decision}</p>`,
    `<p class="muted">${item.latency_s} s. Chamadas ao segundo modelo: ${item.extra_model_calls}.</p>`,
    block("Qualidade", item.quality.usable ? "A foto serve." : "A foto não serve.", item.quality.reason),
    block("Incerteza", item.uncertainty.reliable ? "A probabilidade está firme." : "A probabilidade não está firme.", item.uncertainty.reason),
  ];
  if (item.second_opinion) {
    parts.push(block("Segunda opinião", item.second_opinion.agree ? "Os dois modelos concordam." : "Os dois modelos não concordam.", item.second_opinion.reason));
  }
  parts.push(block("Coordenador", decision, item.rationale));
  $("agents").innerHTML = parts.join("");
  $("run").disabled = false;
};

function block(title, line, reason) {
  return `<div class="agent"><strong>${title}</strong><p>${line}</p><p class="muted">${reason || ""}</p></div>`;
}

loadSample();
</script>
</body>
</html>
"""


class Demo:
    def __init__(self) -> None:
        self.settings = load_settings()
        paths = locate(self.settings)
        prepared = prepare(self.settings, paths["metadata"], paths["images"], paths["cache"])
        choice = fit_threshold(
            prepared.policy_records,
            self.settings["quality"],
            float(self.settings["baseline"]["target_sensitivity"]),
            float(self.settings["baseline"]["threshold_step"]),
            [float(value) for value in self.settings["evaluation"]["sensitivity_targets"]],
        )
        self.threshold = choice.threshold
        self.records = {record.image_id: record for record in prepared.report_records}
        sample = stratified_records(
            prepared.report_records,
            int(self.settings["agents"]["sample_size"]),
            int(self.settings["seed"]),
        )
        self.sample_ids = [record.image_id for record in sample]
        self.images = index_images(paths["images"])
        self.cache = prepared.cache
        self.cache_path = paths["cache"]
        self._agents = None
        self._lock = threading.Lock()

    def case_payload(self, image_id: str) -> dict | None:
        record = self.records.get(image_id)
        if record is None or image_id not in self.images:
            return None
        poor = is_poor(record.sharpness, record.brightness, record.contrast, self.settings["quality"])
        accepted = (not poor) and confidence(record.p_mel) >= self.threshold
        return {
            "image_id": record.image_id,
            "probs": [
                {"code": code, "name": NAMES.get(code, code), "percent": round(value * 100, 2)}
                for code, value in record.probs_primary.items()
            ],
            "binary_call": "mel" if record.p_mel >= 0.5 else "other",
            "sharpness": round(record.sharpness, 2),
            "brightness": round(record.brightness, 2),
            "contrast": round(record.contrast, 2),
            "poor": poor,
            "threshold": self.threshold,
            "confidence": round(confidence(record.p_mel), 4),
            "threshold_accept": accepted,
            "truth_name": NAMES.get(record.dx, record.dx),
        }

    def run_agents(self, image_id: str) -> dict:
        if image_id not in self.records:
            raise KeyError(image_id)
        with self._lock:
            if self._agents is None:
                from agents.graph import build_graph, make_llm_agents, run_case
                from agents.llm import make_llm
                from run_agents import CachedSecondOpinion

                llm = make_llm(self.settings)
                scorer = CachedSecondOpinion(self.settings, self.cache, self.cache_path, self.images)
                self._agents = (build_graph(make_llm_agents(llm, scorer)), run_case)
            app, run_case = self._agents
            from agents.case import to_agent_case

            started = time.perf_counter()
            report = run_case(app, to_agent_case(self.records[image_id], self.settings))
            report["latency_s"] = round(time.perf_counter() - started, 1)
            return report


DEMO: Demo | None = None


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/sample":
            self._send_json({"ids": DEMO.sample_ids})
            return
        if parsed.path == "/api/case":
            image_id = parse_qs(parsed.query).get("image_id", [""])[0]
            payload = DEMO.case_payload(image_id)
            if payload is None:
                self._send_json({"error": "Caso não encontrado no conjunto de relatório."}, 404)
                return
            self._send_json(payload)
            return
        if parsed.path.startswith("/image/"):
            image_id = parsed.path.removeprefix("/image/")
            path = DEMO.images.get(image_id)
            if path is None:
                self._send_json({"error": "Imagem não encontrada."}, 404)
                return
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self._send(200, path.read_bytes(), mime)
            return
        self._send_json({"error": "Endereço não encontrado."}, 404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/agents":
            self._send_json({"error": "Endereço não encontrado."}, 404)
            return
        image_id = parse_qs(parsed.query).get("image_id", [""])[0]
        try:
            report = DEMO.run_agents(image_id)
        except KeyError:
            self._send_json({"error": "Caso não encontrado no conjunto de relatório."}, 404)
            return
        except Exception as exc:
            self._send_json({"error": f"Os agentes não responderam: {exc}"}, 500)
            return
        self._send_json(report)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json; charset=utf-8")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        print(f"{self.address_string()} {format % args}")


def main() -> None:
    global DEMO
    print("Carregando o cache e o limiar...")
    DEMO = Demo()
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("Abra http://127.0.0.1:8765")
    print(f"Limiar congelado: {DEMO.threshold:.2f}. Casos da comparação: {len(DEMO.sample_ids)}.")
    server.serve_forever()


if __name__ == "__main__":
    main()
