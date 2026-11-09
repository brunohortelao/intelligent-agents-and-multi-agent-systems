# SkinGuard AI: o que acontece no código

Este texto serve para explicar o protótipo, peça a peça. O desenho está em [plano.md](plano.md). A ordem em que foi construído está em [passo-a-passo.md](passo-a-passo.md). Os comandos estão em [como-rodar.md](como-rodar.md).

É um trabalho de grupo de Adriane A. Gonçalves (240000004) e Bruno Hortelão (240001083), da disciplina de Agentes Inteligentes e Sistemas Multiagentes, da professora Maryam Abbasi.

Cada secção diz o que a parte faz, o que lhe entra e o que sai.

## 1. A pergunta

Um classificador publicado de lesões de pele devolve sempre uma classe. Devolve-a também quando a fotografia é má ou quando as probabilidades estão espalhadas por várias classes.

O trabalho compara duas políticas que leem as mesmas probabilidades:

- um limiar de confiança fixo, sem modelo de linguagem;
- quatro agentes que aceitam a predição, pedem um segundo modelo ou referenciam o caso para revisão humana.

Não se treina, não se afina e não se grava nenhum peso novo. Os dois classificadores de imagem entram congelados. O código novo é a política de decisão.

A tarefa reportada é binária. Melanoma é a classe `mel`. As outras seis contam como não melanoma. As sete probabilidades conservam-se, porque a entropia e a segunda opinião precisam da distribuição completa.

As sete classes do HAM10000 são:

| Código | Nome |
| --- | --- |
| `nv` | Nevos melanocíticos |
| `mel` | Melanoma |
| `bkl` | Lesões do tipo queratose benigna |
| `bcc` | Carcinoma basocelular |
| `akiec` | Queratoses actínicas e carcinoma intraepitelial |
| `vasc` | Lesões vasculares |
| `df` | Dermatofibroma |

## 2. O percurso de uma imagem

Uma fotografia não entra diretamente nos agentes. Primeiro vira números. O modelo de linguagem só aparece no fim.

```mermaid
flowchart TD
  imagem[Imagem em data/images]
  metadata[Metadata HAM10000]
  dedup[Deduplicacao por hash]
  split[Particao por lesion_id]
  vit[ViT publicado]
  cache[Cache predictions.json]
  qualidadeNum[Nitidez brilho contraste]
  scores[P_mel entropia margem]
  baseline[Limiar fixo]
  caso[Caso sem diagnostico]
  ollama[Ollama qwen2.5]
  grafo[Quatro agentes]
  jsonl[JSONL com dx no fim]

  imagem --> dedup
  metadata --> dedup
  dedup --> split
  imagem --> vit
  vit --> cache
  imagem --> qualidadeNum
  qualidadeNum --> cache
  cache --> scores
  scores --> baseline
  scores --> caso
  qualidadeNum --> caso
  caso --> ollama
  ollama --> grafo
  grafo --> jsonl
```

A ordem prática dos comandos é a mesma: descarregar os dados, construir o cache do ViT, correr o limiar, correr os agentes.

## 3. Onde entra cada modelo

Há três modelos. Cada um entra num sítio diferente e não faz o trabalho dos outros.

### ViT, o classificador principal

O repositório é `Kuldeepmishra3/vit-large-skin-cancer-ham10000`. É um ViT-Large já afinado nas sete classes, com cerca de 303 milhões de parâmetros.

Entra uma vez, em `scripts/build_cache.py`, através de `PrimaryClassifier` em `src/tools/classifiers.py`. O carregamento usa `AutoImageProcessor` e `AutoModelForImageClassification`. O modelo fica em `eval()`. A passagem para a frente corre dentro de `torch.no_grad()`. O dispositivo é CUDA, MPS ou CPU, por esta ordem.

A saída são sete probabilidades. P(melanoma) é a probabilidade da etiqueta `mel`. Essas probabilidades, mais a nitidez, o brilho e o contraste, ficam em `data/cache/predictions.json`.

O ViT não é chamado de dentro do Ollama. Os agentes leem o cache.

### EfficientNet-B2, a segunda opinião

O repositório é `kokulan123/skin-lesion-classifier`. Também tem sete classes, mas o ficheiro publicado é um `best_model_final.pth` com `config.json`, e não um modelo Transformers.

Entra só quando o coordenador pede segunda opinião. Quem o chama é `CachedSecondOpinion`, em `experiments/run_agents.py`. Na primeira escalada daquela imagem, `SecondClassifier` cria a rede com `timm` e `pretrained=False`, carrega o estado publicado e pré-processa a fotografia a 260 pixéis com a média e o desvio padrão da ImageNet descritos no `config.json`. A distribuição fica no mesmo cache, para a imagem não voltar a passar pela rede.

Se o coordenador não escalar, este modelo não corre.

### Ollama, o modelo de linguagem

O modelo é `qwen2.5:7b`. Entra só dentro dos agentes, em `src/agents/llm.py`.

`make_llm` cria um `ChatOpenAI` com o endereço da configuração, `http://localhost:11434/v1`. A chave é a palavra `ollama`. A temperatura é 0. O tempo limite é 120 segundos. O Ollama expõe uma API compatível com a da OpenAI, por isso o grafo não depende de uma biblioteca própria do Ollama.

O que o Qwen faz é ler um prompt em português e devolver um objeto com campos fechados: um booleano ou uma decisão de uma lista, mais uma razão. `invoke_schema` pede essa saída com `with_structured_output`. Se o serviço não responder, o erro pede para confirmar que o Ollama está a correr e que o modelo foi descarregado com `ollama pull qwen2.5:7b`.

O Qwen não vê a imagem. Não recalcula probabilidades. A classe que fica aceite no relatório é calculada no código, a partir de P(mel).

## 4. A configuração

Tudo o que se pode mudar sem editar Python está em `configs/default.yaml`. `src/settings.py` lê esse ficheiro e resolve os caminhos a partir da raiz do projeto.

| Bloco | Para que serve |
| --- | --- |
| `seed: 42` | Fixa a partição e a amostra. A mesma semente dá a mesma divisão. |
| `data` | Caminhos do metadata, das imagens e do cache. |
| `models` | Nomes dos dois repositórios Hugging Face. |
| `split.policy_fraction: 0.3` | 30% das lesões escolhem o limiar. 70% são o relatório. |
| `quality` | Nitidez mínima 80, brilho entre 40 e 220, contraste mínimo 20. |
| `uncertainty` | Margem mínima 0,25 e entropia máxima 1,2. É a rubrica do agente. Não altera pesos. |
| `baseline` | Sensibilidade alvo 0,95 e passo do limiar 0,01. |
| `evaluation.sensitivity_targets` | 0,90 e 0,95, para a taxa de referenciação. |
| `agents.sample_size: 200` | Quantos casos do relatório vão ao Ollama. |
| `cache` | Lote 1 e gravação a cada 25 imagens, porque o ViT é pesado. |
| `llm` | Modelo, endereço, temperatura e tempo limite do Ollama. |
| `results_dir` | Pasta `results/`. |

## 5. Os dados, antes de qualquer agente

O dataset é o HAM10000: 10 015 imagens dermoscópicas. A origem do script é o Harvard Dataverse, `doi:10.7910/DVN/DBW86T`, licença CC BY-NC 4.0. `scripts/download_ham10000.py` só descarrega com `--accept-cc-by-nc`. As imagens e o cache ficam em `data/` e estão fora do Git.

O metadata traz `image_id`, `lesion_id` e `dx`. Várias fotografias podem ser a mesma lesão. Um sorteio por imagem poria a mesma lesão dos dois lados da avaliação.

`src/data/dataset.py` faz três coisas, por esta ordem:

1. Lê o metadata. O ficheiro publicado é TSV com campos entre aspas.
2. Calcula um hash perceptual de 8 por 8 pixéis. Se duas imagens tiverem o mesmo hash, fica a de `image_id` menor.
3. Separa as lesões com a semente 42. Todas as fotos de uma lesão vão para o mesmo lado: política ou relatório.

Não há partição de treino, porque nenhum modelo é ajustado nestes dados. `assert_no_leak` confirma que lesões, imagens e hashes não se repetem entre as duas partes.

`src/pipeline.py` junta isto ao cache. `prepare` devolve dois conjuntos de `CaseRecord`: um para escolher o limiar e outro para o relatório. Cada registo tem o identificador, o diagnóstico, as probabilidades do ViT e as três medidas de qualidade. Se uma imagem do metadata não estiver no cache, fica de fora. Se o diagnóstico no cache não bater certo com o metadata, o caso é rejeitado.

`src/agents/case.py` constrói o dicionário que os agentes recebem. Entram o `image_id`, as três medidas, os limiares da configuração e os números já calculados da distribuição: P(mel), confiança, entropia, margem, as duas classes mais prováveis e a chamada binária. `dx` e `lesion_id` não entram. Se aparecerem, a função levanta um erro. `run_case`, no grafo, repete essa verificação antes de chamar o Ollama.

O diagnóstico real só é escrito no JSONL depois de o grafo devolver o relatório. Serve para calcular as métricas. Não serve para decidir.

## 6. As ferramentas numéricas

Estas funções não são agentes. Não chamam o Ollama. Produzem os números que os prompts citam. O relatório copia estes números. A frase que o Qwen escreve pode citar os mesmos valores, mas a métrica não é lida dessa frase.

### Qualidade

`src/tools/quality.py` passa a imagem a cinzento e mede três coisas:

- nitidez, a variância do Laplaciano;
- brilho, a média dos pixéis;
- contraste, o desvio padrão.

`is_poor` marca a imagem como má se a nitidez for inferior a 80, o brilho sair de 40–220, ou o contraste for inferior a 20. Essa flag chama-se `tool_poor`. É determinística. Não é um modelo aprendido. Também não apanha pelos, gel, régua ou marcador.

Estas medidas são gravadas no cache juntamente com as probabilidades do ViT, para o agente não precisar de reabrir a imagem.

### Probabilidades

`src/tools/scores.py` parte da softmax do ViT:

- `p_mel` é a probabilidade de `mel`;
- `confidence` é `max(P, 1-P)`, a confiança da chamada binária;
- `entropy` é a entropia da distribuição das sete classes;
- `margin` é a diferença entre a classe mais provável e a segunda;
- `binary_call` é `mel` quando P(mel) é pelo menos 0,5, e `other` nos outros casos.

Não há calibrador. A softmax publicada pode ser excessivamente confiante. A rubrica de incerteza usa entropia e margem além do valor máximo.

### Cache

`src/tools/cache.py` lê e grava `data/cache/predictions.json`. Se os nomes dos modelos no ficheiro não baterem certo com `configs/default.yaml`, a leitura falha. Assim um cache feito com outro checkpoint não entra na avaliação sem se notar.

## 7. O limiar fixo

O baseline é a política sem LLM. Está em `src/baseline/threshold.py`. `experiments/run_baseline.py` é quem o corre.

Um caso é aceite quando as duas condições se verificam: a ferramenta de qualidade não marcou a imagem como má, e a confiança é pelo menos o limiar. Caso contrário a decisão é `refer`. A predição, aceite ou não, continua a ser melanoma quando P(mel) é pelo menos 0,5.

O limiar não é escolhido à mão no conjunto que vai ser citado. Na partição de política percorre-se uma grelha de 0,50 a 0,99, de 0,01 em 0,01. Fica o ponto que atinge pelo menos 95% de sensibilidade de sistema com a maior cobertura. Esse número é depois aplicado às lesões de relatório.

Na corrida já feita, o limiar escolhido foi 0,76. Na partição de política a sensibilidade de sistema chegou a 95,1%. No relatório, com 6 782 imagens e 771 melanomas, os números de `results/baseline_metrics.json` são:

| Medida | Valor |
| --- | --- |
| Cobertura | 23,2% (1 575 aceites) |
| Taxa de referenciação | 76,8% |
| Sensibilidade nos aceites | 83,7% |
| Especificidade nos aceites | 98,1% |
| Erro nos aceites | 4,5% |
| Sensibilidade do sistema | 93,9% |
| Especificidade do sistema | 21,0% |
| AUROC | 0,974 |

A sensibilidade do sistema, em `src/eval/metrics.py`, conta um melanoma como apanhado em dois casos: foi aceite e a predição é melanoma, ou foi referenciado. Referenciar quase tudo faz este número subir. A cobertura e o erro entre os aceites têm de ser lidos ao lado.

A AUROC usa P(mel) em todos os casos e não depende do limiar. É a discriminação do ViT congelado. Os dois modelos de visão foram treinados no HAM10000, e as partições originais não estão identificadas imagem a imagem, por isso este valor é otimista como medida do classificador. A comparação entre políticas continua válida, porque as duas leem o mesmo cache.

## 8. Como um agente foi construído

Os quatro agentes seguem o mesmo padrão, em `src/agents/`.

1. Uma função monta duas mensagens em português: o papel do agente e os números do caso.
2. `invoke_schema` envia essas mensagens ao Ollama e exige um objeto Pydantic de `src/agents/schemas.py`.
3. A função devolve esse objeto e, ao lado, os números que a ferramenta já tinha calculado.

O schema fecha a decisão. O agente de qualidade só pode devolver `usable` e `reason`. O de incerteza, `reliable` e `reason`. O de segunda opinião, `agree` e `reason`. O coordenador, na primeira passagem, só pode devolver `accept`, `second_opinion` ou `abstain`. No fecho, só `accept` ou `abstain`.

### Agente de qualidade

Ficheiro: `src/agents/quality.py`. Schema: `QualityJudgement`.

Entra a nitidez, o brilho, o contraste e os limiares. O prompt manda `usable=false` quando algum valor viola o limiar, e `usable=true` só quando todos estão dentro. A razão tem de citar o valor medido e o limiar.

Sai `usable`, a razão, os três números e `tool_poor`. O booleano do modelo e a flag da ferramenta ficam os dois no JSONL. Dá para ver quando a frase e a medição divergem.

### Agente de incerteza

Ficheiro: `src/agents/uncertainty.py`. Schema: `UncertaintyJudgement`.

Entra a distribuição das sete classes, P(mel), a entropia, a margem e as duas classes do topo. O prompt diz que o caso não é fiável quando a margem é inferior a 0,25 ou a entropia é superior a 1,2. O agente não volta a fazer as contas.

Sai `reliable`, a razão, a entropia, a margem, P(mel) e as etiquetas do topo.

### Coordenador, primeira passagem

Ficheiro: `src/agents/coordinator.py`, função `run_first_decision`. Schema: `FirstDecision`.

Entram P(mel), a confiança, a chamada binária, o parecer de qualidade e o parecer de incerteza. Nesta altura ainda não há segunda opinião, e o prompt diz isso.

A saída é uma de três decisões:

- `accept` confia na predição do classificador principal;
- `second_opinion` pede o EfficientNet;
- `abstain` referencia o caso, sem predição aceite.

### Agente de segunda opinião

Ficheiro: `src/agents/second_opinion.py`. Schema: `SecondOpinionJudgement`.

Só corre se a primeira decisão for `second_opinion`. Entram as duas distribuições. O prompt manda `agree=true` apenas quando a decisão binária, P(mel) de pelo menos 0,5, é a mesma nos dois modelos.

O código grava também `tool_agree`, que faz essa comparação em Python. Os dois P(mel) e as duas chamadas binárias ficam no relatório. Há no máximo uma chamada extra ao segundo modelo.

### Coordenador, fecho

Função `run_final_decision`. Schema: `FinalDecision`.

Entram os pareceres anteriores e a segunda opinião. As decisões permitidas passam a ser só `accept` e `abstain`. O prompt manda referenciar se os modelos discordam na decisão de melanoma ou se a qualidade foi marcada como má.

Se o modelo pedir outra escalada, ou se a primeira decisão foi escalar e a segunda opinião não chegou a correr, `src/agents/graph.py` troca a decisão para `abstain` e marca `coerced`.

### Quem escolhe a classe

`build_report`, no mesmo ficheiro do coordenador, escreve o relatório. `accepted` é verdadeiro quando a decisão final é `accept`. `accepted_prediction` é a `binary_call` já calculada, `mel` ou `other`, e só existe se o caso foi aceite. O texto do modelo fica no campo `rationale`. Não escolhe a classe.

O relatório lista `agents_used`, `tools_used` e `extra_model_calls`, que é 0 ou 1.

## 9. O grafo

`src/agents/graph.py` usa LangGraph. A ordem é fixa.

```mermaid
flowchart TD
  inicio[Caso sem dx]
  qualidade[Agente de qualidade]
  incerteza[Agente de incerteza]
  coordenador[Coordenador]
  segunda[Segunda opiniao]
  fecho[Coordenador fecha]
  direto[Usa a primeira decisao]
  relatorio[Relatorio]

  inicio --> qualidade
  qualidade --> incerteza
  incerteza --> coordenador
  coordenador -->|second_opinion| segunda
  coordenador -->|accept ou abstain| direto
  segunda --> fecho
  fecho --> relatorio
  direto --> relatorio
```

`make_llm_agents` liga cada nó ao mesmo cliente do Ollama. O nó da segunda opinião é o único que chama `score_second`, e essa função é o `CachedSecondOpinion` da experiência.

Qualidade e incerteza correm sempre, porque o coordenador precisa dos dois pareceres. O custo variável é a segunda opinião: uma chamada ao EfficientNet e mais uma chamada ao Qwen.

`run_case` recebe o caso, confirma que `dx` e `lesion_id` não estão lá, invoca o grafo e devolve o relatório.

## 10. Como ler um caso concreto

`results/agent_cases.jsonl` tem, hoje, cinco casos. Servem para mostrar o formato. Não são o resultado da amostra de 200. `results/comparison.json` também tem `n_cases: 5`.

Em cada linha lê-se, por esta ordem:

- `image_id` e, no fim da linha, `dx` e `lesion_id`, escritos depois do grafo;
- `decision`, `accepted` e `accepted_prediction`;
- `agents_used` e `tools_used`;
- `quality.tool_poor` ao lado de `quality.usable`;
- `uncertainty.margin`, `uncertainty.entropy` e `uncertainty.reliable`;
- `second_opinion`, que é `null` quando o EfficientNet não correu;
- `rationale`, a frase do coordenador;
- `latency_ms` e `extra_model_calls`.

Dois casos chegam para mostrar os dois ramos.

`ISIC_0026618` pediu segunda opinião. A nitidez medida é 28,5, abaixo de 80, e `tool_poor` é verdadeiro. A margem é 0,999 e a entropia é 0,003. Pela rubrica, margem alta e entropia baixa seriam um caso fiável. O Qwen marcou `reliable=false` e escreveu que 0,999 é inferior a 0,25 e que 0,003 é superior a 1,2. O coordenador escalou. O EfficientNet devolveu P(mel) 0,162. As duas chamadas binárias são `other`, por isso `tool_agree` é verdadeiro. O agente de segunda opinião marcou `agree=false`. A decisão final foi `abstain`. O diagnóstico, escrito depois, é `nv`. A latência foi cerca de 46 segundos.

`ISIC_0034101` foi aceite sem segunda opinião. P(mel) do ViT é 0,9997, a margem é 0,9995 e `tool_poor` é falso, com nitidez 167,5. O agente de incerteza marcou o caso como fiável. O agente de qualidade marcou `usable=false`, embora a nitidez esteja acima de 80 e a ferramenta não tenha marcado a imagem como má. O coordenador aceitou. A predição aceite é `mel`. O diagnóstico, escrito depois, também é `mel`. A latência foi cerca de 29 segundos.

Os outros três casos, `ISIC_0027787`, `ISIC_0028551` e `ISIC_0033809`, foram referenciados sem EfficientNet. Nos três a nitidez está abaixo de 80.

Esta divergência entre a frase e a ferramenta é uma dificuldade real do protótipo. Por isso o JSONL guarda `tool_poor` e `tool_agree` ao lado do texto. Na explicação, a decisão do grafo conta, e a razão do modelo confere-se com esses campos.

## 11. O que já está medido

A pasta `results/` está fora do Git. Os ficheiros são:

| Ficheiro | O que contém |
| --- | --- |
| `split_report.json` | Lesões em cada parte e duplicados removidos. |
| `baseline_threshold.json` | Limiar 0,76, a curva na partição de política e a referenciação para 90% e 95%. |
| `baseline_metrics.json` | O limiar nas 6 782 imagens de relatório. É o número que já se pode citar. |
| `baseline_cases.jsonl` | Uma linha por imagem dessa avaliação. |
| `agent_cases.jsonl` | Os cinco casos do ensaio, com razão, ferramentas e latência. |
| `agent_metrics.json` | Métricas desses cinco casos. |
| `comparison.json` | Limiar e agentes nos mesmos cinco casos, mais o custo. |

No ensaio, as duas políticas aceitaram 1 caso e referenciaram 4. Houve 1 chamada ao EfficientNet. A latência média foi cerca de 28 segundos. A sensibilidade 1,0 desse ficheiro vem do tamanho da amostra: havia um melanoma evidente e quatro imagens com nitidez baixa.

A comparação que responde à pergunta do trabalho ainda não foi corrida. O comando, na raiz do projeto e com o ambiente ativo, é:

```bash
python experiments/run_agents.py
```

Sem `--fresh`, os cinco casos já escritos são saltados. A amostra definida na configuração tem 200 casos, estratificados em `src/eval/sample.py` entre melanoma e o resto e entre confiança alta e baixa, com o corte de confiança em 0,8. No fim, `comparison.json` passa a ter as duas políticas nesses mesmos casos: erro nos aceites, cobertura, sensibilidade do sistema, taxa de referenciação para 0,90 e 0,95, chamadas extra e latência média.

Uma política que referencia quase tudo sobe a sensibilidade do sistema. O ganho lê-se quando, à mesma sensibilidade, cobre mais casos ou erra menos nos que aceita, e quando esse ganho compensa a latência e as chamadas ao segundo modelo.

`pytest` corre 21 testes. Não descarregam imagens nem pesos. Verificam a partição, a deduplicação, o limiar, as métricas, a ausência do diagnóstico nos prompts e o grafo: aceitar sem segunda opinião, escalar uma vez e converter uma segunda escalada em referenciação.

## 12. Mapa dos ficheiros

Para apontar o ecrã durante a explicação:

| Ficheiro | Função, numa frase |
| --- | --- |
| `configs/default.yaml` | Caminhos, semente, limiares, modelos e o bloco do Ollama. |
| `requirements.txt` | PyTorch, Transformers, timm, OpenCV, LangGraph, Pydantic e o cliente da API. |
| `scripts/download_ham10000.py` | Descarrega o metadata e, com `--images`, as fotografias, depois de se aceitar a licença. |
| `scripts/build_cache.py` | Corre o ViT uma vez e grava probabilidades e qualidade. |
| `src/settings.py` | Lê a configuração e resolve os caminhos. |
| `src/files.py` | Lê e escreve JSON e JSONL. |
| `src/data/records.py` | O registo de um caso: identificadores, diagnóstico, probabilidades e qualidade. |
| `src/data/sources.py` | O DOI, a licença e os ficheiros do Dataverse. |
| `src/data/dataset.py` | Metadata, hash, deduplicação e partição por lesão. |
| `src/pipeline.py` | Junta metadata, partição e cache, e confirma que não há fuga. |
| `src/tools/classifiers.py` | Carrega o ViT e o EfficientNet, só em inferência. |
| `src/tools/cache.py` | Lê e grava o JSON de probabilidades. |
| `src/tools/quality.py` | Laplaciano, brilho, contraste e a flag `tool_poor`. |
| `src/tools/scores.py` | P(mel), confiança, entropia, margem e a chamada binária. |
| `src/baseline/threshold.py` | A grelha do limiar e a regra aceitar ou referenciar. |
| `src/eval/metrics.py` | Cobertura, sensibilidade, especificidade, AUROC, erro e custo. |
| `src/eval/sample.py` | A amostra estratificada que vai ao Ollama. |
| `src/agents/schemas.py` | Os campos fechados que o Qwen tem de devolver. |
| `src/agents/llm.py` | A ligação ao Ollama e a validação da saída. |
| `src/agents/text.py` | Formata os números do prompt com seis casas decimais. |
| `src/agents/case.py` | Monta o caso do agente e recusa o diagnóstico. |
| `src/agents/quality.py` | O agente de qualidade. |
| `src/agents/uncertainty.py` | O agente de incerteza. |
| `src/agents/second_opinion.py` | O agente que compara os dois classificadores. |
| `src/agents/coordinator.py` | As duas decisões do coordenador e o relatório. |
| `src/agents/graph.py` | A ordem dos nós e o ramo da segunda opinião. |
| `experiments/run_baseline.py` | Escolhe o limiar na política e avalia-o no relatório. |
| `experiments/run_agents.py` | Corre o grafo na amostra e escreve a comparação. |
| `tests/` | Os 21 testes que não precisam de imagens nem de pesos. |

O PH2, a calibração da softmax e a validação cruzada da proposta original ficaram de fora. O protótipo mede a política de aceitar, escalar ou referenciar, nas probabilidades já publicadas.
