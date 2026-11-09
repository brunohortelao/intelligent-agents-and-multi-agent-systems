# Agentes Inteligentes e Sistemas Multiagentes
Professora: Maryam Abbasi

Equipa:
- Adriane A. Gonçalves (240000004) 
- Bruno Hortelão (240001083)
# SkinGuard AI

Sistema de agentes para rastreio de melanoma no dataset [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000). Utilizando classificadores já publicados, com o objetivo de realizar comparação entre um limiar de confiança fixo e quatro agentes: qualidade, incerteza, segunda opinião e coordenador.

Não tem o objetivo de se é um dispositivo clínico.

O plano de implementação foi realizado com o Curso e o Grok e está disponivel em [docs/plano.md](docs/plano.md). 

A explicação de como foi construído está em [docs/passo-a-passo.md](docs/passo-a-passo.md).

A explicação de cada parte do código, para apresentar o trabalho, está em [docs/explicacao.md](docs/explicacao.md). 

Os comandos para testar e correr estão em [docs/como-rodar.md](docs/como-rodar.md). 

A apresentação do projeto está em [docs/SkinGuardAI_AgentesInteligentes.pptx](docs/SkinGuardAI_AgentesInteligentes.pptx).
ß
## Modelos e dados

- Classificador principal: `Kuldeepmishra3/vit-large-skin-cancer-ham10000`
- Segunda opinião, só quando o coordenador escala: `kokulan123/skin-lesion-classifier`
- Dataset: HAM10000, Harvard Dataverse `doi:10.7910/DVN/DBW86T`, licença CC BY-NC 4.0

Os dois modelos foram treinados no HAM10000. A AUROC absoluta não mede generalização do classificador. A comparação vale porque as duas políticas leem o mesmo cache de probabilidades.

## Preparar

Python 3.11 ou superior.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

LLM local, com a API compatível com OpenAI. O modelo e o endereço estão em `configs/default.yaml`.

```bash
ollama pull qwen2.5:7b
ollama serve
```

Descarregar o metadata e, em seguida, as imagens:

```bash
python scripts/download_ham10000.py --accept-cc-by-nc
python scripts/download_ham10000.py --accept-cc-by-nc --images
python scripts/build_cache.py
```

O cache do ViT corre uma vez. O EfficientNet-B2 só é chamado nos casos escalados.

## Experiências

O limiar é escolhido em 30% das lesões. O relatório usa as lesões restantes. A mesma lesão não entra nas duas partes.

```bash
python experiments/run_baseline.py
python experiments/run_agents.py
```

`agents.sample_size` em `configs/default.yaml` limita o número de casos enviados ao LLM. `--limit` substitui esse valor e `--fresh` ignora o JSONL já escrito.

Os resultados ficam em `results/`: métricas do limiar, métricas dos agentes, casos em JSONL e `comparison.json` com as duas políticas nos mesmos casos.

## Testes

```bash
pytest
```

Os testes não descarregam modelos nem imagens clínicas. Cobrem a partição por lesão, a deduplicação, o limiar, as métricas e o grafo dos agentes.

## Limites conhecidos

- A confiança da softmax não foi recalibrada. O agente de incerteza usa entropia e margem, com a rubrica de `configs/default.yaml`.
- Nitidez, brilho e contraste não apanham pelos, gel, régua ou marcador.
- Referenciar quase todos os casos sobe a sensibilidade do sistema. A cobertura sai ao lado do erro.
- O coordenador pode escrever uma razão que os números não sustentam. O JSONL guarda as saídas das ferramentas ao lado do texto, incluindo `tool_poor` e `tool_agree`.
