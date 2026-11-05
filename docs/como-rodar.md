# Como rodar e testar

Comandos a partir da raiz do repositório. Há dois caminhos: os testes automáticos, que não precisam de imagens nem de modelos, e a experiência completa, que descarrega o HAM10000, corre o ViT e chama o Ollama.

## 1. Ambiente

Python 3.11 ou superior. Nesta máquina o interpretador usado foi o 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Nas vezes seguintes basta `source .venv/bin/activate`.

## 2. Testes automáticos

```bash
pytest
```

São 21 testes. Não descarregam imagens clínicas nem pesos. Verificam a partição por lesão, a deduplicação, o limiar fixo, as métricas e o grafo dos agentes: aceitar sem segunda opinião, escalar uma vez e converter uma segunda escalada em referenciação. O `pytest.ini` já adiciona `src` ao caminho de importação.

Um teste a falhar aqui é um problema de código. Ainda não diz nada sobre o dataset nem sobre o LLM.

## 3. Experiência completa

### Modelo de linguagem

O endereço e o nome estão em `configs/default.yaml`: `qwen2.5:7b` em `http://localhost:11434/v1`, temperatura 0.

```bash
ollama pull qwen2.5:7b
ollama serve
```

Deixa o `ollama serve` a correr noutra janela. Sem isto, `experiments/run_agents.py` falha ao contactar o LLM. O baseline não usa o Ollama.

### Dados

A licença do HAM10000 é CC BY-NC 4.0. O script só descarrega com essa confirmação. As imagens ocupam cerca de 3 GB e não entram no Git.

```bash
python scripts/download_ham10000.py --accept-cc-by-nc
python scripts/download_ham10000.py --accept-cc-by-nc --images
python scripts/build_cache.py
```

O primeiro comando traz o metadata (`data/HAM10000_metadata.tab`). O segundo traz e extrai os dois zips para `data/images/`. O terceiro corre o ViT-Large uma vez e grava `data/cache/predictions.json`. Pode demorar. Se for interrompido, volta a correr o mesmo comando: as imagens que já estão no cache são saltadas.

Para um ensaio curto, gera o cache só das primeiras imagens, por `image_id`:

```bash
python scripts/build_cache.py --limit 20
```

O EfficientNet-B2 da segunda opinião não corre neste passo. Só é chamado quando o coordenador escala um caso.

### Baseline e agentes

```bash
python experiments/run_baseline.py
python experiments/run_agents.py
```

O baseline escolhe o limiar em 30% das lesões e avalia-o nas restantes. Não chama o LLM.

Os agentes usam, por omissão, 200 casos estratificados desse conjunto de relatório (`agents.sample_size` em `configs/default.yaml`). Cada caso é uma chamada ao Ollama. Para o primeiro contacto:

```bash
python experiments/run_agents.py --limit 5 --fresh
```

`--limit` substitui o tamanho da amostra. `--fresh` apaga `results/agent_cases.jsonl` e recomeça. Sem `--fresh`, os `image_id` já escritos são saltados, por isso uma corrida interrompida continua de onde ficou.

## 4. Onde está o resultado

Tudo em `results/`, pasta ignorada pelo Git:

- `split_report.json` — lesões em cada parte e duplicados removidos
- `baseline_threshold.json` — limiar escolhido e a curva de cobertura
- `baseline_metrics.json` e `baseline_cases.jsonl`
- `agent_metrics.json` e `agent_cases.jsonl` — decisão, razão, ferramentas e latência de cada caso
- `comparison.json` — limiar fixo e agentes nos mesmos casos

## 5. Ordem mínima

```bash
source .venv/bin/activate
pytest
ollama pull qwen2.5:7b
python scripts/download_ham10000.py --accept-cc-by-nc --images
python scripts/build_cache.py
python experiments/run_baseline.py
python experiments/run_agents.py --limit 5 --fresh
```

`ollama serve` tem de estar ativo antes de `run_agents.py`.
