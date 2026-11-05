# SkinGuard AI: como foi feito

Este documento explica, por ordem, como o protótipo foi construído. O desenho que se seguiu está em [plano.md](plano.md). Os comandos para repetir a experiência estão no [README](../README.md).

É um trabalho de grupo de Adriane A. Gonçalves (240000004) e Bruno Hortelão (240001083), da disciplina de Agentes Inteligentes e Sistemas Multiagentes, da professora Maryam Abbasi.

O objetivo não foi criar um classificador de lesões. Um modelo publicado já devolve sempre uma classe, mesmo quando a imagem é má ou o caso é ambíguo. O que se construiu foi uma comparação: um limiar de confiança fixo, de um lado, e um sistema de agentes que aceita a predição, pede um segundo modelo ou referencia o caso, do outro.

## 1. Linguagem e ambiente

A linguagem é Python 3.11 ou superior. As dependências estão em `requirements.txt`: PyTorch, Transformers e timm para a inferência, pandas para o metadata, scikit-learn para as métricas, OpenCV para a qualidade da imagem, LangGraph e Pydantic para os agentes, e um cliente compatível com a API OpenAI para falar com o Ollama.

A configuração única está em `configs/default.yaml`: caminhos dos dados, nomes dos modelos, semente, limiares de qualidade e de incerteza, sensibilidade alvo e o modelo de linguagem (`qwen2.5:7b`, temperatura 0).

## 2. O que ficou de fora de propósito

Não há ciclo de treino, nem épocas, nem gravação de pesos novos. Em `src/tools/classifiers.py` os dois modelos são postos em `eval()` e a passagem para a frente corre dentro de `torch.no_grad()`.

O diagnóstico real da lesão também não entra na decisão. O caso enviado aos agentes leva probabilidades e métricas. O campo `dx` só é acrescentado ao JSONL depois de o grafo fechar o relatório, para se poder calcular as métricas.

## 3. Dataset

O dataset primário é o HAM10000: 10.015 imagens dermoscópicas e sete diagnósticos (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`). A pergunta clínica do projeto é binária. Melanoma é a classe `mel`. As outras seis contam como não melanoma, mas as sete probabilidades conservam-se porque a entropia e a segunda opinião precisam da distribuição completa.

A origem usada no script é o Harvard Dataverse, `doi:10.7910/DVN/DBW86T`, licença CC BY-NC 4.0. `scripts/download_ham10000.py` recusa descarregar sem `--accept-cc-by-nc`. O metadata publicado é o ficheiro `HAM10000_metadata.tab`. As imagens, os zips e o cache ficam em `data/` e estão no `.gitignore`.

O PH2 ficou de fora. A proposta trata-o como validação externa opcional, e o acesso ainda teria de ser confirmado.

## 4. Partição por lesão e duplicados

Várias fotografias do HAM10000 pertencem à mesma lesão (`lesion_id`). Um sorteio por imagem poria a mesma lesão dos dois lados e inflacionaria o resultado.

`src/data/dataset.py` faz três coisas, por esta ordem:

1. Lê `lesion_id`, `image_id` e `dx`.
2. Calcula um hash perceptual de 8 por 8 pixéis. Se duas imagens tiverem o mesmo hash, fica a de `image_id` menor.
3. Separa as lesões com a semente 42: 30% escolhem o limiar, 70% são o relatório. Todas as fotos de uma lesão vão para o mesmo lado.

Não há partição de treino, porque nenhum modelo é ajustado nestes dados. `assert_no_leak` confirma que lesões, imagens e hashes não se repetem entre as duas partes.

## 5. Classificadores publicados e cache

O classificador principal é o ViT-Large `Kuldeepmishra3/vit-large-skin-cancer-ham10000`, já afinado nas sete classes. `scripts/build_cache.py` percorre as imagens que sobreviveram à deduplicação, corre o ViT uma vez e grava, por `image_id`, as sete probabilidades, a nitidez, o brilho e o contraste. O ficheiro é `data/cache/predictions.json`. Se o script for interrompido, retoma a partir das imagens que já têm `probs_primary`. O lote por omissão é 1, porque o ViT-Large tem cerca de 303 milhões de parâmetros.

A segunda opinião é o EfficientNet-B2 `kokulan123/skin-lesion-classifier`. O repositório traz `config.json` e `best_model_final.pth`, não um modelo Transformers. O código cria a rede com `timm` e `pretrained=False`, carrega o estado publicado e pré-processa a imagem a 260 pixéis com a normalização ImageNet descrita nesse `config.json`. Este modelo não corre no `build_cache`. Corre na primeira vez em que o coordenador escala aquele caso, e a distribuição fica no mesmo JSON para não se repetir.

Os agentes nunca vêem a imagem. Lêem o cache.

## 6. Qualidade e incerteza, sem modelo novo

A qualidade está em `src/tools/quality.py`. A imagem passa a cinzento e medem-se três números:

- nitidez, a variância do Laplaciano;
- brilho, a média dos pixéis;
- contraste, o desvio padrão.

Com os valores de `configs/default.yaml`, a ferramenta marca a imagem como má se a nitidez for inferior a 80, o brilho sair do intervalo 40–220, ou o contraste for inferior a 20. Isto não é um modelo aprendido. Também não apanha pelos, gel, régua ou marcador. Esse limite fica registado.

A incerteza está em `src/tools/scores.py`. A partir da softmax do ViT calculam-se P(`mel`), a confiança `max(P, 1-P)`, a entropia da distribuição e a margem entre as duas classes mais prováveis. Não se ajustou um calibrador. A rubrica dada ao agente de incerteza, também na config, trata o caso como pouco fiável quando a margem é inferior a 0,25 ou a entropia é superior a 1,2.

## 7. Baseline: limiar fixo

`src/baseline/threshold.py` é o workflow sem LLM. Um caso é aceite quando a qualidade não é má e a confiança passa o limiar. Caso contrário é referenciado (`refer`). A predição, aceite ou não, é melanoma quando `P(mel) >= 0.5`.

O limiar não é escolhido à mão no conjunto que vai ser reportado. Na partição de política percorre-se uma grelha de 0,50 a 0,99, de 0,01 em 0,01. Fica o limiar que atinge pelo menos 95% de sensibilidade de sistema com a maior cobertura. `experiments/run_baseline.py` congela esse número e avalia-o nas lesões de relatório.

Sensibilidade de sistema, em `src/eval/metrics.py`: um melanoma conta como apanhado se for aceite e previsto como melanoma, ou se for referenciado. Referenciar quase tudo faz esta sensibilidade subir. Por isso a cobertura e o erro entre os casos aceites saem ao lado. A AUROC usa P(`mel`) em todos os casos da avaliação e não depende do limiar. É a mesma para as duas políticas, porque o classificador é o mesmo.

## 8. Os quatro agentes

O grafo está em `src/agents/graph.py`. A ordem é fixa:

```mermaid
flowchart TD
  caso[Caso em cache] --> qualidade[Agente de qualidade]
  qualidade --> incerteza[Agente de incerteza]
  incerteza --> coordenador[Coordenador]
  coordenador -->|aceitar ou abster| relatorio[Relatorio]
  coordenador -->|escalar| segunda[Segunda opiniao]
  segunda --> fecho[Coordenador fecha]
  fecho --> relatorio
```

Cada agente é uma chamada ao LLM com saída validada por Pydantic (`src/agents/schemas.py`). O cliente, em `src/agents/llm.py`, fala com o Ollama no endereço compatível com OpenAI. Temperatura 0. Se o serviço não responder, o erro pede para confirmar o `ollama serve` e o `ollama pull`.

1. **Qualidade** (`src/agents/quality.py`). Recebe os três números e os limiares. Devolve `usable` e uma razão que deve citar o valor e o limiar. O código anexa os números medidos e `tool_poor`.
2. **Incerteza** (`src/agents/uncertainty.py`). Recebe a distribuição, a entropia e a margem já calculadas. Devolve `reliable` e a razão. Não volta a fazer as contas.
3. **Coordenador, primeira passagem** (`src/agents/coordinator.py`). Vê as duas mensagens e P(`mel`). Pode aceitar, pedir segunda opinião ou abster-se. Ainda não lhe é mostrada a distribuição do EfficientNet.
4. **Segunda opinião** (`src/agents/second_opinion.py`), só se o coordenador escalar. Compara as duas distribuições. `agree` é verdadeiro apenas quando os dois modelos dão a mesma decisão binária. O código grava os dois P(`mel`) e `tool_agree`.
5. **Coordenador, fecho.** Já só pode aceitar ou abster-se. Se pedir outra escalada, o grafo referencia o caso e marca `coerced`. O mesmo acontece se a primeira decisão for escalar e a segunda opinião não chegar a correr.

`build_report` escreve a predição a partir de P(`mel)`. O texto do modelo não escolhe a classe. O relatório lista os agentes e as ferramentas usados, a razão, e quantas chamadas extra houve ao segundo modelo (0 ou 1).

`src/agents/case.py` monta o dicionário do agente e recusa incluir `dx` ou `lesion_id`. `run_case` repete essa verificação antes de invocar o grafo.

## 9. Comparação

`experiments/run_agents.py` usa a mesma partição de relatório e o mesmo limiar do baseline. Os agentes não percorrem as 10.015 imagens: `src/eval/sample.py` tira um subconjunto estratificado, por omissão 200 casos, equilibrado entre melanoma e o resto e entre confiança alta e baixa (limiar de confiança 0,8). `--limit` muda o tamanho. `--fresh` apaga o JSONL e recomeça. Sem `--fresh`, os `image_id` já escritos são saltados.

Cada caso demora o que o LLM demorar. A latência é medida à volta do grafo e gravada no JSONL. No fim escreve-se `results/comparison.json` com as duas políticas nos mesmos casos: sensibilidade nos aceites, sensibilidade de sistema, especificidade, AUROC, cobertura, erro nos aceites, taxa de referenciação, chamadas extra ao segundo modelo e latência média.

Ficheiros em `results/`, também fora do Git:

- `split_report.json` — lesões, imagens e duplicados removidos;
- `baseline_threshold.json` — limiar, curva e a referenciação necessária para 90% e 95% na partição de política;
- `baseline_cases.jsonl` e `baseline_metrics.json`;
- `agent_cases.jsonl` e `agent_metrics.json`;
- `comparison.json`.

## 10. Dificuldades encontradas

- **Os modelos já foram treinados no HAM10000.** As partições originais não estão identificadas imagem a imagem, por isso a AUROC absoluta não mede generalização. A comparação entre políticas mantém-se, porque as duas leem o mesmo cache.
- **O ViT-Large é pesado.** Sem cache, cada agente repetiria a inferência. O cache separa o custo da visão do custo do LLM.
- **O segundo repositório não é um modelo Transformers.** Foi preciso ler o `config.json` publicado e carregar o `state_dict` com timm, em vez de usar o mesmo `pipeline` do ViT.
- **Melanoma é minoria**, cerca de 11%. Acurácia sozinha não descreve o rastreio. A sensibilidade vem sempre com a cobertura.
- **A softmax não foi calibrada.** Pode ser excessivamente confiante. A incerteza usa entropia e margem além do máximo da distribuição.
- **A qualidade clássica falha em artefactos dermoscópicos** como pelos, gel, régua e marcador.
- **O LLM não é determinístico por garantia**, mesmo com temperatura 0. Os schemas Pydantic limitam as decisões permitidas, e uma segunda escalada é convertida em referenciação.
- **O modelo pode inventar a razão.** Por isso o JSONL guarda a flag da ferramenta ao lado do texto (`tool_poor`, `tool_agree`). Dá para ver quando a narrativa e a medição divergem.
- **Chamar o LLM em todo o HAM10000** tornaria a experiência lenta e cara. O desenho é cache completo da visão e amostra estratificada para os agentes.
- **A licença é não comercial.** Imagens e pesos descarregados não entram no repositório.

## 11. Testes

`pytest` corre 21 testes. Não descarregam imagens nem pesos. Cobrem a leitura do metadata, a partição por lesão, a deduplicação, a junção do cache sem misturar lesões, o limiar que referencia o melanoma incerto, as métricas, a amostra estratificada, o facto de o diagnóstico não aparecer nos prompts, e o grafo: aceitar sem segunda opinião, escalar uma vez e abster-se, e converter uma segunda escalada em referenciação.
