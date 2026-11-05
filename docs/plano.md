# SkinGuard AI: plano de implementação

Protótipo em Python 3.11 ou superior para a disciplina de Agentes Inteligentes e Sistemas Multiagentes, da professora Maryam Abbasi. Trabalho de grupo de Adriane A. Gonçalves (240000004) e Bruno Hortelão (240001083). Não se treina, não se afina e não se altera nenhum modelo de visão. Os classificadores já publicados entram congelados, em inferência (`torch.no_grad()` e `model.eval()`), e o código novo é o sistema de agentes: qualidade, incerteza, segunda opinião e um coordenador que aceita, escala ou se abstém.

O contributo é a política de decisão, não o classificador. O percurso de como isto foi construído está em [passo-a-passo.md](passo-a-passo.md).

## Decisão de desenho

Os dois workflows usam as mesmas probabilidades em cache:

- **Não agentic:** limiar fixo sobre a confiança de P(`mel`) do classificador principal, com uma verificação de qualidade por regras.
- **Agentic:** quatro agentes. Nenhum deles recebe a imagem. Recebem scores, métricas e mensagens dos outros agentes.

```mermaid
flowchart TD
  img[Imagem HAM10000] --> vit[ViT publicado]
  vit --> cache[Cache de probabilidades]
  cache --> base[Limiar fixo]
  base --> accBase[Aceitar ou referenciar]
  cache --> qualidade[Agente de qualidade]
  qualidade --> incerteza[Agente de incerteza]
  incerteza --> coord[Agente coordenador]
  coord -->|caso ambiguo| ag2[Agente de segunda opiniao]
  eff[Segundo modelo publicado] --> ag2
  ag2 --> fecho[Coordenador fecha]
  coord -->|aceitar ou abster| report[Relatorio]
  fecho --> report
```

Qualidade e incerteza correm sempre, porque essas leituras já estão em cache e o coordenador precisa delas para decidir. Só o agente de segunda opinião é opcional. Essa chamada extra é o custo que a experiência tem de justificar.

## Modelos já criados

Usados apenas como ferramentas, sem `Trainer`, sem épocas e sem gravar pesos novos.

- **Classificador principal:** [Kuldeepmishra3/vit-large-skin-cancer-ham10000](https://huggingface.co/Kuldeepmishra3/vit-large-skin-cancer-ham10000). ViT-Large já afinado nas 7 classes do HAM10000 (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`). Carrega com `AutoModelForImageClassification` e corre em avaliação. P(melanoma) é a probabilidade da etiqueta `mel`.
- **Segunda opinião:** [kokulan123/skin-lesion-classifier](https://huggingface.co/kokulan123/skin-lesion-classifier), EfficientNet-B2 já treinado no HAM10000, também nas 7 classes. O repositório publica `config.json` e `best_model_final.pth`, por isso o carregamento usa `timm` com `pretrained=False` e o `state_dict` publicado. Corre só quando o coordenador escala.

A inferência do ViT corre uma vez por imagem. Probabilidades, nitidez, brilho e contraste ficam em JSON. Os agentes leem esse ficheiro. O ViT-Large não é chamado de dentro do ciclo do LLM. O EfficientNet-B2 é calculado na primeira escalada de cada imagem e também fica no cache.

## Ferramentas e linguagem

- **Linguagem:** Python 3.11 ou superior, `venv`, `requirements.txt`.
- **Inferência:** `transformers`, `torch`, `timm`, Pillow. Sem loop de treino.
- **Dados e métricas:** pandas, NumPy, scikit-learn (AUROC, sensibilidade, especificidade).
- **Qualidade de imagem:** OpenCV. Variância do Laplaciano, brilho e contraste. Não é um modelo aprendido; devolve números e uma flag.
- **Agentes:** LangGraph e Pydantic. LLM local via Ollama (`qwen2.5:7b`), `temperature=0`. A interface é a API compatível com OpenAI, para trocar o modelo sem reescrever o grafo.
- **Registo:** JSONL por caso (predição, confiança, agentes e ferramentas usados, razão, latência, chamadas extra) e `seed` fixa.

## Agentes

Cada agente devolve uma mensagem estruturada, não texto livre. Os números do relatório são copiados das ferramentas. O texto do modelo só traz a decisão e a razão.

- **Agente de qualidade.** Entrada: nitidez, brilho, contraste e os limiares. Saída: `usable` e a razão. O código grava também `tool_poor`, a flag determinística da mesma medição.
- **Agente de incerteza.** Entrada: distribuição das 7 classes do ViT, entropia e margem. Saída: `reliable` e a razão. Não recalibra nem ajusta parâmetros.
- **Agente de segunda opinião.** Entrada: as duas distribuições. Saída: `agree` e a razão. O código grava também `tool_agree`, que compara as duas decisões binárias (`P(mel) >= 0.5`). Inativo até o coordenador o chamar.
- **Agente coordenador.** Primeiro decide `accept`, `second_opinion` ou `abstain`. Se escalar, volta a decidir só entre `accept` e `abstain`. A predição aceite é `mel` quando `P(mel) >= 0.5`. O diagnóstico real não entra no prompt.

O baseline não usa LLM. Aceita quando a confiança `max(P(mel), 1-P(mel))` passa o limiar e a qualidade não é má. Caso contrário referencia. O limiar escolhe-se em 30% das lesões e reporta-se nas restantes, para não escolher o corte nos mesmos casos que entram na tabela final.

## Dataset

- **Primário:** HAM10000, 10.015 imagens dermoscópicas, Harvard Dataverse `doi:10.7910/DVN/DBW86T`. Metadata com `image_id`, `lesion_id` e `dx`. Imagens fora do Git. `scripts/download_ham10000.py` exige `--accept-cc-by-nc` e regista a licença CC BY-NC 4.0.
- **Partição:** por `lesion_id`, 30% para escolher o limiar e 70% para o relatório. Não existe partição de treino. Deduplicação por hash perceptual antes da partição.
- **PH2:** validação externa opcional. Não entra neste protótipo enquanto o acesso e a licença não estiverem confirmados.

A tarefa reportada é binária: `mel` contra as outras seis classes. As sete probabilidades mantêm-se porque a entropia e a segunda opinião precisam delas.

## Estrutura de código

- `src/data/dataset.py` — metadata, deduplicação, partição por `lesion_id`.
- `src/tools/classifiers.py` — carregar os dois checkpoints. Só inferência.
- `src/tools/cache.py` — ler e gravar o JSON de probabilidades.
- `src/tools/quality.py` — métricas OpenCV.
- `src/tools/scores.py` — P(`mel`), confiança, entropia e margem.
- `src/baseline/threshold.py` — limiar fixo.
- `src/agents/` — os quatro agentes, os schemas e o grafo LangGraph em `src/agents/graph.py`.
- `src/eval/metrics.py` — sensibilidade, especificidade, AUROC, cobertura contra erro, taxa de referenciação para 90% e 95% de sensibilidade, chamadas extra e latência.
- `experiments/run_baseline.py` e `experiments/run_agents.py` — o mesmo conjunto de lesões de relatório. Os agentes usam um subconjunto estratificado.
- `configs/default.yaml` — repositórios Hugging Face, modelo LLM, limiares e caminhos.

Ordem de execução: descarregar dados, gerar o cache do ViT, correr o baseline, correr os agentes. Os agentes só arrancam quando o cache do classificador principal existe.

## O que medir

Nos casos aceites e no conjunto completo: sensibilidade e especificidade para melanoma, AUROC, cobertura contra erro, e a fração referenciada para as sensibilidades alvo (90% e 95%). No sistema de agentes: que agente foi chamado, o motivo, e o custo extra face ao limiar.

A sensibilidade de sistema conta um melanoma como apanhado quando a predição aceite é melanoma ou quando o caso é referenciado. A curva do baseline, com vários limiares na partição de política, é o controlo. Referenciar quase tudo sobe essa sensibilidade; a cobertura sai ao lado do erro.

## Dificuldades previstas

- **Os checkpoints já viram o HAM10000.** O ViT e o EfficientNet-B2 foram treinados neste dataset, e as partições públicas não estão identificadas imagem a imagem. A AUROC absoluta fica otimista e não mede generalização do classificador. A comparação continua válida porque as duas políticas leem o mesmo cache. O que se avalia é a escalada e a abstenção.
- **ViT-Large é pesado.** São cerca de 303M de parâmetros. A inferência corre uma vez e fica em cache. Sem esse cache, cada decisão do agente repetiria o modelo.
- **Desbalanceamento.** Melanoma é cerca de 11% das imagens. Acurácia isolada não serve. Reporta-se sensibilidade com a cobertura ao lado.
- **Softmax mal calibrada.** Não se treina um calibrador. A confiança publicada pode ser excessiva. O agente de incerteza usa entropia e margem, não só o valor máximo.
- **Qualidade dermoscópica.** Nitidez e brilho não apanham pelos, gel, régua ou marcador.
- **Não determinismo do LLM.** A mesma entrada pode gerar decisões diferentes. Mitigação: `temperature=0`, schema Pydantic, e a possibilidade de repetir um subconjunto para medir acordo entre corridas.
- **Custo do LLM.** O cache de visão pode cobrir o teste inteiro. Os agentes correm num subconjunto estratificado (melanoma e não melanoma, confiança alta e baixa). O custo reportado sai das chamadas reais.
- **Narrativa inventada.** O coordenador pode justificar uma escalada que os números não sustentam. O JSONL guarda `tool_poor` e `tool_agree` ao lado do texto.
- **Licenças.** HAM10000 é CC BY-NC. Não se versionam imagens nem pesos descarregados.
- **Fuga entre lesões.** Várias fotos partilham `lesion_id`. A partição do limiar e a do relatório são por lesão, senão o corte é escolhido em duplicados do teste.
