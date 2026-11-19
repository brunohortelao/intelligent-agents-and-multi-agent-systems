# SkinGuard AI

O SkinGuard AI compara duas formas de decidir o que fazer com a resposta de um classificador de pele já publicado. Um limiar de confiança fixo e quatro agentes leem as mesmas probabilidades do HAM10000: aceitam a predição, pedem um segundo modelo uma vez, ou passam o caso adiante. O projeto não treina um modelo de imagem e não é um dispositivo médico.

Disciplina de Agentes Inteligentes e Sistemas Multiagentes, professora Maryam Abbasi. Grupo 1.

## Equipe

- Adriane A. Gonçalves (240000004)
- Bruno Hortelão (240001083)

Contatos: 240001083@esg.ipsantarem.pt; 240001083@esg.ipsantarem.pt

## Instalação

Python 3.12. As bibliotecas e as versões estão em `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

O modelo de linguagem é local. Não há chave de um serviço pago. Em `configs/default.yaml`, o campo da chave é a palavra `ollama`.

```bash
brew install ollama
brew services start ollama
ollama pull qwen2.5:7b
```

O serviço precisa estar no ar antes dos agentes. Se o `brew services` já o iniciou, não rode `ollama serve` ao mesmo tempo.

## Como executar

Os comandos rodam na raiz do repositório. As imagens ocupam cerca de 3 GB, licença CC BY-NC 4.0, e não entram no Git. O script só baixa depois da confirmação da licença.

```bash
python scripts/download_ham10000.py --accept-cc-by-nc --images
python scripts/build_cache.py
python experiments/run_baseline.py
python experiments/run_agents.py
pytest
```

`download_ham10000.py` traz o metadata e os dois zips de imagens. `build_cache.py` roda o Vision Transformer uma vez. `run_baseline.py` escolhe o limiar em 30% das lesões e avalia as restantes. `run_agents.py` usa os 200 casos de `agents.sample_size` em `configs/default.yaml`. `--limit` troca esse número. `--fresh` apaga `results/agent_cases.jsonl` e recomeça. Sem `--fresh`, os casos já escritos são pulados.

O EfficientNet-B2 só é chamado quando o coordenador pede a segunda opinião. O limiar não usa o Ollama.

## O que aparece quando a execução dá certo

`pytest` termina com `21 passed`. Não baixa imagens nem pesos.

`download_ham10000.py` imprime a licença e, no fim, a pasta `data/`.

`build_cache.py` imprime o dispositivo, uma barra de progresso e o caminho `data/cache/predictions.json`. Se uma imagem faltar, o script para e mostra o `image_id`.

`run_baseline.py` imprime o limiar escolhido e as métricas do conjunto de relatório. Na execução concluída, o limiar foi 0,76 e a sensibilidade do sistema nas 6.782 imagens foi 0,939. Os arquivos ficam em `results/`.

`run_agents.py` começa com `Amostra: 200 casos` e imprime uma linha por caso, com a decisão e as chamadas extra. No fim, imprime o resumo das duas políticas e o caminho de `results/comparison.json`. Na execução concluída, os agentes aceitaram 11 casos, passaram 189 adiante e fizeram 73 chamadas ao segundo modelo, com latência média de cerca de 32,9 segundos.

## Estrutura do repositório

- `configs/default.yaml` — caminhos, semente, limiares, modelos e o endereço do Ollama.
- `src/data/` — leitura do metadata, deduplicação e partição por lesão.
- `src/tools/` — Vision Transformer, EfficientNet-B2, cache, qualidade e probabilidades.
- `src/baseline/` — limiar fixo.
- `src/agents/` — os quatro agentes, os esquemas e o grafo.
- `src/eval/` — métricas e amostra estratificada.
- `experiments/` — rodar o limiar e os agentes.
- `scripts/` — baixar o HAM10000 e construir o cache.
- `tests/` — 21 testes, sem imagens clínicas.
- `data/` e `results/` — imagens, cache e métricas. Ficam de fora do Git porque os arquivos são grandes. Os comandos acima os reconstroem.

## Limites conhecidos

- A confiança da softmax não foi recalibrada.
- Nitidez, brilho e contraste não detectam pelos, gel, régua ou marcador.
- Passar um melanoma adiante conta como detecção. A sensibilidade do sistema só se lê junto com a cobertura.
- Em 183 dos 200 casos, o parecer de incerteza não seguiu a regra numérica. A classe aceita sai do código, quando P(mel) é pelo menos 0,5.
