# Previsão do vencedor de rounds de CS:GO com CNN 1D e GRU

**Introdução ao Aprendizado Profundo – Segundo Trabalho – 2026-2**
**Equipe:** [PREENCHER: nome da equipe e dos integrantes (no máximo 2)]
**Tema (lista de sugestões):** 3 – Predição de séries temporais: comparar CNN 1D e redes recorrentes (RNN)
**Código e dados:** repositório `TrabalhoIA` (branch `aprendizado-profundo-cnn1d-gru`), notebook `passo13_cnn1d_gru (rascunho - Claude).ipynb`, base `csgo_round_snapshots.csv`

---

## 1. Definição do problema e aplicações

**Problema.** Dado o estado de um round de CS:GO num instante, prever qual time vence o round: Contra-Terroristas (CT) ou Terroristas (T), com uma probabilidade. É uma **classificação binária**.

A base de dados registra cada round como uma **sequência de fotos** (*snapshots*) tiradas a cada ~20 s de jogo. Cada foto tem 96 colunas de estado mais o rótulo: tempo restante, placar, mapa, bomba plantada, vida, colete, capacetes, dinheiro, kits de desarme, jogadores vivos e contagem de cada arma e granada de cada time. Por isso o problema pode ser tratado como uma **série temporal multivariada**. Para cada instante *t*, a rede recebe as fotos *t−7, …, t* do mesmo round e devolve a probabilidade de vitória do CT. Só fotos do passado são usadas, nunca do futuro.

A pergunta central do trabalho: **ver como o round evoluiu (a sequência) ajuda a prever melhor do que olhar só a foto atual?** Para responder, comparamos:
- uma CNN 1D causal;
- uma rede recorrente GRU;
- a mesma GRU vendo só a foto atual (ablação);
- o Gradient Boosting, melhor modelo da primeira fase do projeto.

**Possíveis aplicações**
- **Probabilidade de vitória ao vivo** em transmissões, para mostrar ao público como cada evento (uma eliminação, a bomba plantada) muda as chances.
- **Análise tática e treino de equipes**: medir quanto cada ação ou situação mudou a probabilidade de vitória. É a ideia de "valorar ações de jogadores" de Xenopoulos et al. (2020), que usa um modelo de probabilidade de vitória como base.
- **Avaliação de jogadores**: somar as variações de probabilidade causadas por um jogador ao longo das partidas.
- **Detecção de momentos decisivos** para gerar destaques (*highlights*) automaticamente.
- **Base para outros esportes**: qualquer partida descrita por estados em sequência (futebol, basquete) admite a mesma formulação.

## 2. Referências utilizadas

**Dados**
- Lillelund, C. *CS:GO Round Winner Classification*. Kaggle. https://www.kaggle.com/datasets/christianlillelund/csgo-round-winner-classification. Origem do arquivo `csgo_round_snapshots.csv`.

**Arquiteturas e treinamento (artigos)**
- Cho, K. et al. *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP 2014. arXiv:1406.1078. Artigo que propôs a GRU.
- Hochreiter, S.; Schmidhuber, J. *Long Short-Term Memory*. Neural Computation 9(8), 1997. Base das redes recorrentes com portas.
- Staudemeyer, R. C.; Morris, E. R. *Understanding LSTM – a tutorial into Long Short-Term Memory Recurrent Neural Networks*. arXiv:1909.09586, 2019. Indicado no enunciado.
- Hewamalage, H.; Bergmeir, C.; Bandara, K. *Recurrent Neural Networks for Time Series Forecasting: Current status and future directions*. International Journal of Forecasting 37(1), 2021, p. 388–427. Indicado no enunciado.
- Bai, S.; Kolter, J. Z.; Koltun, V. *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*. arXiv:1803.01271, 2018. Convoluções causais em sequências.
- Krizhevsky, A.; Sutskever, I.; Hinton, G. *ImageNet classification with deep convolutional neural networks*. Commun. ACM 60(6), 2017, p. 84–90. Indicado no enunciado, para as CNNs.
- Kingma, D. P.; Ba, J. *Adam: A Method for Stochastic Optimization*. ICLR 2015. arXiv:1412.6980.
- Srivastava, N. et al. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR 15, 2014, p. 1929–1958.
- Prechelt, L. *Early Stopping – But When?* Em: *Neural Networks: Tricks of the Trade*, Springer, 1998.

**Contexto (dados tabulares e e-sports)**
- Grinsztajn, L.; Oyallon, E.; Varoquaux, G. *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022 (Datasets and Benchmarks). arXiv:2207.08815.
- Shwartz-Ziv, R.; Armon, A. *Tabular data: Deep learning is not all you need*. Information Fusion 81, 2022. arXiv:2106.03253.
- Xenopoulos, P.; Doraiswamy, H.; Silva, C. *Valuing Player Actions in Counter-Strike: Global Offensive*. IEEE Big Data 2020. arXiv:2011.01324.
- Xenopoulos, P.; Silva, C. *ESTA: An Esports Trajectory and Action Dataset*. arXiv:2209.09861, 2022.
- *Graph Neural Networks to Predict Sports Outcomes*. arXiv:2207.14124, 2022.

**Bibliotecas e documentação**
- Paszke, A. et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. NeurIPS 2019. Documentação de `torch.nn.Conv1d`, `torch.nn.GRU`, `torch.nn.BCEWithLogitsLoss` e `torch.optim.Adam`: https://pytorch.org/docs/stable/
- Pedregosa, F. et al. *Scikit-learn: Machine Learning in Python*. JMLR 12, 2011. Usado para o Gradient Boosting (`HistGradientBoostingClassifier`).
- pandas, NumPy e Matplotlib: preparação dos dados e gráficos.

**Uso de IA**
- Claude (Anthropic), assistente de IA, usado para ajudar a escrever o código do passo 13 (CNN 1D e GRU), o notebook, este relatório e a apresentação. Todos os números foram gerados pela execução do código no repositório.
- [PREENCHER: outras IAs, tutoriais ou vídeos usados pela equipe nas fases anteriores do projeto, se houver.]

## 3. Arquitetura da solução

### 3.1 CNN 1D causal
Uma convolução 1D desliza filtros ao longo do eixo do **tempo**. Cada filtro olha *k* fotos consecutivas, com todos os atributos de cada uma, e detecta um padrão local, como "o CT perdeu dois jogadores e a bomba foi plantada nas últimas fotos". A convolução é **causal**: a sequência é preenchida só à esquerda, então a saída no instante *t* depende apenas de *t, t−1, t−2, …* e nunca do futuro (Bai et al., 2018). Duas camadas de núcleo 3 empilhadas dão um campo receptivo de 5 fotos (~100 s de jogo).

### 3.2 GRU (rede recorrente)
A GRU (Cho et al., 2014) lê as fotos **em ordem** e mantém um estado oculto **h** que resume o que já aconteceu no round. A cada passo, duas portas decidem o que fazer:
- a **porta de reinício** *r* decide quanto do passado usar para calcular o candidato a novo estado;
- a **porta de atualização** *z* decide quanto do estado antigo manter e quanto trocar pelo candidato.

Ela resolve o mesmo problema de memória da LSTM (Hochreiter & Schmidhuber, 1997), com menos parâmetros. O estado depois da última foto (a atual) é usado para a classificação.

### 3.3 Por que comparar as duas
O enunciado do tema 3 pede essa comparação. As duas representam formas diferentes de "memória":
- **CNN 1D:** padrões locais de tamanho fixo, com processamento paralelo e treino rápido.
- **GRU:** memória acumulada de tamanho variável, com processamento sequencial.

A ablação "GRU janela 1" usa a mesma GRU vendo **só a foto atual**. Ela isola quanto o histórico contribui.

## 4. Implementação

Arquivo: `passo13_cnn1d_gru (rascunho - Claude).py`, também na forma de notebook executado (`.ipynb`). O código usa PyTorch 2.15 (CPU). A preparação reaproveita as funções de `preparacao.py`.

**Pré-processamento**
1. Leitura do CSV e numeração dos rounds (`marcar_rounds`): um round novo começa no período de compra.
2. **Correção de rótulos** (`limpar_rotulos`): remove a 1ª foto do período de compra de cada round, cujo rótulo pertence ao round anterior. Essa descoberta é da primeira fase do projeto. Ficam 106.856 fotos de 15.554 rounds.
3. O mapa vira colunas 0/1 e os atributos derivados de `criar_atributos` são adicionados (valor do equipamento e diferenças CT − T). Total: **111 atributos por foto**.
4. **Padronização** (média 0, desvio 1), com estatísticas calculadas **só no treino**.

**Divisão dos dados (em ordem, sem embaralhar)**
- Mesma regra da primeira fase: os primeiros 80% das fotos são treino e os últimos 20% são teste. Assim o mesmo round não aparece dos dois lados e não há vazamento.
- Dentro do treino, os últimos 15% são **validação**. Resultado: treino 72.661, validação 12.823 e teste 21.372 fotos.

**Entrada e saída**
- **Entrada:** tensor `(lote, 8, 112)`, ou seja, as 8 fotos mais recentes do mesmo round × (111 atributos + 1 canal de máscara).
- **Preenchimento:** quando o round ainda tem menos de 8 fotos, as posições iniciais recebem zeros e a máscara vale 0 nelas (1 nas fotos reais).
- **Saída:** um *logit* por foto. A sigmoide dele é P(CT vence) e a classe prevista é CT se P > 0,5.

**Camadas**

| | CNN 1D causal | GRU |
|---|---|---|
| Camada 1 | `Conv1d(112 → C, núcleo 3)`, pad causal + ReLU + Dropout | `GRU(112 → H)`, 1 camada |
| Camada 2 | `Conv1d(C → C, núcleo 3)`, pad causal + ReLU | — |
| Leitura | saída no último instante + Dropout | estado oculto final + Dropout |
| Saída | `Linear(C → 1)` | `Linear(H → 1)` |

C e H valem 64 (configuração base) ou 32 (configuração regularizada).

**Função de perda:** entropia cruzada binária com logits (`BCEWithLogitsLoss`), numericamente estável por combinar a sigmoide e o logaritmo.

**Otimização**
- Otimizador **Adam** (Kingma & Ba, 2015) com decaimento de pesos (regularização L2), em minilotes de 256 fotos. A **ordem dos lotes** é embaralhada a cada época; a ordem das fotos dentro de cada janela não muda.
- **Parada antecipada** (Prechelt, 1998): até 30 épocas, interrompendo após 5 épocas sem melhora da perda de validação. Os pesos da melhor época são restaurados.

**Modificações efetuadas**
1. Convolução **causal**, para não olhar o futuro.
2. Canal de **máscara** para rounds curtos.
3. **Correção de rótulos** herdada da primeira fase.
4. Divisão temporal, sem embaralhar, para evitar vazamento entre fotos do mesmo round.
5. Uma segunda configuração **mais regularizada**: com a primeira, as redes decoravam o treino em 1 a 4 épocas.

## 5. Treinamento, teste e resultados

### 5.1 Hiperparâmetros

| Hiperparâmetro | base | regularizada |
|---|---|---|
| Filtros (CNN) / unidades ocultas (GRU) | 64 | 32 |
| Dropout | 0,2 | 0,5 |
| Taxa de aprendizado (Adam) | 1e-3 | 3e-4 |
| Decaimento de pesos (L2) | 1e-5 | 1e-4 |
| Tamanho do lote | 256 | 256 |
| Máximo de épocas / paciência | 30 / 5 | 30 / 5 |
| Janela (fotos por entrada) | 8 | 8 |
| Semente | 42 | 42 |

**Escolha da configuração:** feita pela menor perda de validação, sem olhar o teste.
- **CNN 1D:** venceu a configuração **regularizada** (perda de validação 0,5123 contra 0,5146).
- **GRU:** venceu a **base** (0,5096 contra 0,5097), um empate na prática.
- **Ablação "GRU janela 1":** usa a configuração escolhida da GRU.

### 5.2 Convergência

![Curvas de convergência](graficos_aprendizado_profundo%20(rascunho%20-%20Claude)/curvas_convergencia.png)

*Tracejado = treino; contínuo = validação; o ponto marca a época escolhida.*

- **Configuração base:** as redes **sobreajustam muito rápido**. A perda de treino cai sem parar, mas a de validação é mínima na 1ª época (CNN) ou na 2ª (GRU) e depois sobe. Na GRU base, a acurácia de treino passa de 82% na 7ª época, enquanto a de validação cai para 69%.
- **Configuração regularizada:** com menos unidades, mais dropout, taxa menor e mais decaimento, a perda de validação fica estável por muito mais tempo. A GRU regularizada só parou na 21ª época, e a melhor foi a 16ª. Mesmo assim, o **nível** da perda de validação quase não muda (~0,51). As duas configurações chegam ao mesmo teto.
- **Diferença entre treino e validação:** fica em torno de 4 a 5 pontos de acurácia, mesmo na melhor época. Uma parte é sobreajuste. Outra parte é que a validação vem de **partidas posteriores** do arquivo, porque a divisão é em ordem; mudanças de época do jogo, mapas e times podem deixá-la mais difícil.
- **Tempo de treino na CPU:** de 6 s (GRU janela 1) a 40 s (GRU regularizada) por modelo.

### 5.3 Resultados em treino, validação e teste

O teste (21.372 fotos) foi avaliado com os pesos da melhor época de validação de cada rede. "Compra" é o período de compra, antes de o round começar (`time_left > 170`); "andamento" é o resto do round.

| Modelo | Acurácia treino | Acurácia validação | **Acurácia teste** | Teste: compra | Teste: andamento | Brier (teste) |
|---|---|---|---|---|---|---|
| **CNN 1D regularizada** (escolhida) | 74,6% | 70,5% | **71,8%** | 56,1% | 74,1% | 0,173 |
| CNN 1D base | 74,7% | 70,9% | 71,5% | 55,4% | 73,9% | 0,175 |
| **GRU base** (escolhida) | 75,1% | 70,1% | **71,6%** | 56,1% | 74,0% | 0,174 |
| GRU regularizada | 75,4% | 70,7% | 71,4% | 55,7% | 73,7% | 0,176 |
| GRU janela 1 (sem histórico) | 75,2% | 70,7% | 71,0% | 54,9% | 73,4% | 0,177 |
| Gradient Boosting (passo 7) | — | — | **71,8%** | 55,3% | 74,3% | **0,171** |
| Chute fixo | — | — | 50% | — | — | 0,250 |

*Brier score: erro quadrático médio da probabilidade (menor é melhor). "Chute fixo" é o valor de referência do README do projeto.*

Os modelos não escolhidos também aparecem na tabela, por transparência. A escolha foi feita só pela validação: a CNN 1D base e a GRU regularizada não foram escolhidas e tiveram resultados parecidos no teste.

![Acurácia por posição da foto no round](graficos_aprendizado_profundo%20(rascunho%20-%20Claude)/acuracia_por_posicao.png)

### 5.4 Análise

1. **CNN 1D x GRU.** As duas ficaram muito próximas: 71,8% contra 71,6% no teste e 70,5% contra 70,1% na validação. A CNN 1D treina mais rápido e, na configuração escolhida, tem cerca de 40% dos parâmetros da GRU (13.921 contra 34.241).
2. **O histórico ajuda pouco.** A GRU com janela de 8 fotos acertou 71,6% e a mesma GRU vendo só a foto atual acertou 71,0%: +0,6 ponto. O gráfico por posição mostra o ganho concentrado na 2ª e 3ª fotos do round. É um ganho pequeno, da mesma ordem da variação entre execuções: uma primeira execução, com só a configuração base, deu 71,4% para a GRU janela 8 e 71,5% para a janela 1. A explicação provável é que cada foto já resume o estado acumulado do round (jogadores vivos, vida, bomba, tempo), então ver as fotos anteriores acrescenta pouca informação nova.
3. **Redes x Gradient Boosting.** A CNN 1D empatou com o Gradient Boosting em acurácia (71,8%), mas o Gradient Boosting tem probabilidades um pouco melhores (Brier 0,171 contra 0,173). Isso é coerente com a literatura: em dados tabulares, modelos de árvore costumam igualar ou superar redes profundas (Grinsztajn et al., 2022; Shwartz-Ziv & Armon, 2022).
4. **Onde os modelos erram.** Todos acertam ~55% no período de compra, quando todos os jogadores estão vivos e o resultado é incerto, e ~74% com o round em andamento. A acurácia sobe até a 6ª foto do round e cai nos rounds muito longos (8ª foto em diante), provavelmente porque um round que dura muito tende a estar equilibrado. Essa hipótese não foi testada.
5. **Limite dos dados.** O teto de ~72% é parecido para todos os modelos e configurações. Isso indica que o limite está na informação disponível (a base não tem posição dos jogadores, nomes dos times nem nível de habilidade), não na arquitetura.

### 5.5 Conclusões
- As duas arquiteturas de séries temporais funcionaram e convergiram, desde que controladas com dropout, decaimento de pesos e parada antecipada.
- A CNN 1D causal regularizada foi a melhor rede (71,8% no teste), empatada com o melhor modelo da primeira fase.
- Tratar o round como sequência trouxe um ganho pequeno (+0,6 ponto na GRU), dentro da variação entre execuções.
- **Trabalhos futuros:** usar a posição dos jogadores no mapa (extraída das demos), com redes em grafo ou Transformers; incluir a força dos times.

### 5.6 Reprodutibilidade
```
.\.venv\Scripts\python.exe -m pip install -r "requirements (rascunho - Claude).txt"
.\.venv\Scripts\python.exe "passo13_cnn1d_gru (rascunho - Claude).py"
.\.venv\Scripts\python.exe "gerar_apresentacao (rascunho - Claude).py"
```
A semente é fixa (42), mas o treino na CPU com várias threads não é bit a bit determinístico. Os números podem variar alguns décimos de ponto entre execuções.
