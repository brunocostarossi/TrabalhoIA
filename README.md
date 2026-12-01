# Previsão do vencedor de rounds de CS:GO

Projeto da disciplina Introdução ao Aprendizado Profundo (2026-2), de Bruno Costa Rossi: dado o estado de um round de CS:GO em um momento qualquer (tempo restante, jogadores vivos, vida, equipamento, bomba...), prever qual time vai vencer o round, Contra-Terroristas (CT) ou Terroristas (T), e com qual probabilidade.

O projeto tem duas fases:

1. **Modelos clássicos** (passos 1 a 12): limpeza da base, comparação de modelos, Gradient Boosting como modelo final, calibração e uma interface de placar.
2. **Aprendizado profundo** (passo 13): o round tratado como série temporal, com uma **CNN 1D causal** e uma **GRU** em PyTorch, comparadas com o Gradient Boosting.

**Resultado:** a CNN 1D e o Gradient Boosting acertaram 71,8% em dados nunca vistos (o chute dá 50%), e a GRU acertou 71,6%. As probabilidades estão bem calibradas: Brier score de 0,171 a 0,173, contra 0,250 do chute.

## Dados

[CS:GO Round Winner Classification](https://www.kaggle.com/datasets/christianlillelund/csgo-round-winner-classification) (Kaggle), arquivo `csgo_round_snapshots.csv`, incluído no repositório.

- 122.410 linhas e 97 colunas, sem valores faltantes.
- Cada linha é uma **foto** de um round em um momento (a cada ~20 s), não um round inteiro. Um mesmo round aparece várias vezes, em ordem.
- O alvo é `round_winner` (`CT` ou `T`).

## Como rodar

Python 3.14. Na pasta do projeto:

```
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install pandas numpy scikit-learn matplotlib
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe passo13_cnn1d_gru.py
```

O `torch` só é necessário para o passo 13. As versões usadas foram pandas 3.1.0, NumPy 2.5.4, scikit-learn 1.9.1, Matplotlib 3.11.2 e PyTorch 2.15.0 (CPU). Para abrir o notebook `passo13_cnn1d_gru.ipynb`, instale também o `ipykernel`.

Todos os scripts rodam da mesma forma, a partir da pasta do projeto.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `passo1_preparacao.py` | Módulo de apoio usado pelos outros scripts: leitura, conversão para números, separação treino/teste, engenharia de atributos e correção de rótulos |
| `passo2_preparacao_baseline.py` | Chute fixo e Regressão Logística |
| `passo3_comparar_modelos.py` | Regressão Logística x Random Forest x Gradient Boosting |
| `passo4_importancia.py` | Importância das variáveis por permutação em grupo |
| `passo5_engenharia_atributos.py` | Atributos novos (diferenças CT − T, valor do equipamento) com validação cruzada temporal |
| `passo6_demonstracao.py` | Modelo final + cenários inventados ("e se...?") |
| `passo7_rotulos_e_momento.py` | Correção dos rótulos e resultado final no teste |
| `passo8_calibracao.py` | Teste de calibração das probabilidades e Brier score |
| `passo9_rede_neural.py` | Primeira comparação com redes neurais densas (scikit-learn) |
| `passo10_graficos.py` | Gera os gráficos da pasta `graficos/` |
| `passo11_interface.py` | Gera os dados da página de rodadas reais (`interface/placar_dados.js`) |
| `passo12_modelo_simulador.py` | Treina o modelo do simulador (sem dinheiro) e o exporta para JavaScript (`interface/modelo_simulador.js`) |
| `passo13_cnn1d_gru.py` | **Aprendizado profundo:** CNN 1D causal e GRU em PyTorch sobre janelas de 8 fotos do mesmo round; gera `graficos_aprendizado_profundo/` |
| `passo13_cnn1d_gru.ipynb` | O mesmo passo 13 em notebook, já executado, com as saídas |
| `interface/` | Páginas do placar: `simulador.html` (montar um cenário) e `placar.html` (rodadas reais), com o código comum em `placar_comum.js` e `placar_comum.css` |

> **Atenção:** os passos 2 a 5 usam os rótulos **originais** do CSV, antes da descoberta descrita no item 3 abaixo. Eles foram mantidos para mostrar a evolução do projeto, e suas notas ficam cerca de 3 pontos acima do resultado final.

## Fase 1: modelos clássicos

### 1. Vazamento de dados na divisão treino/teste
Como cada round aparece em várias fotos, uma divisão **aleatória** coloca fotos do mesmo round no treino e no teste, e o modelo "reconhece" o round em vez de prever. Com divisão aleatória, a Random Forest chegou a 88,4% e o Gradient Boosting a 78,4%, números inflados. Por isso, todos os experimentos separam treino e teste **em ordem** (`shuffle=False`): os primeiros 80% para treino e os últimos 20% para teste.

### 2. Escolha do modelo
Com validação cruzada temporal (`TimeSeriesSplit`, 5 blocos, só dentro do treino), já com os rótulos corrigidos:

| Modelo | Validação |
|---|---|
| Regressão Logística | 72,0% |
| Random Forest | 72,3% |
| **Gradient Boosting** (`HistGradientBoostingClassifier`) | **72,3%** |
| Rede neural densa, 1 camada (64) | 68,7% |
| Rede neural densa, 2 camadas (128, 64) | 67,5% |
| Rede neural densa, 3 camadas (256, 128, 64) | 67,5% |

O Gradient Boosting empatou com a Random Forest e foi escolhido por ser mais rápido e decorar menos o treino (80% no treino contra 99,7% da Random Forest). As redes densas, que olham uma foto por vez, perderam, o que é coerente com a literatura sobre dados tabulares (ver Referências). Isso motivou a fase 2, em que as redes passam a ver a sequência de fotos do round.

### 3. Erro de rótulo na base
A **1ª foto** do período de compra (`time_left > 170`) após cada round já mostra o round novo (placar atualizado, todos vivos), mas o rótulo dela é o vencedor do round que **acabou de terminar**. Verificação nos casos em que o round anterior e o seguinte tiveram vencedores diferentes:

| Foto do período de compra | Rótulo = round anterior | Rótulo = próximo round |
|---|---|---|
| 1ª | 99,6% | 0,4% |
| 2ª e seguintes | ≤ 0,5% | ≥ 99,5% |

Essas fotos (~12% da base) são removidas por `limpar_rotulos` em `passo1_preparacao.py`. Antes da correção, o modelo ganhava pontos "prevendo o passado": a importância do dinheiro caiu de 2,3 para 0,6 ponto depois da correção.

A mesma investigação mostrou que, contando **rounds** (e não fotos), o CT vence 51,6% nesta base. Rounds vencidos pelo T geram mais fotos (7,2 contra 6,5 por round), o que inverte a proporção quando se contam linhas.

### 4. Resultado do Gradient Boosting (teste usado uma única vez)

| | Acurácia |
|---|---|
| **Geral** | **71,8%** |
| Período de compra (antes do round começar) | 55% |
| Round em andamento | 74% |

![Linha do tempo da acurácia](graficos/linha_do_tempo_acuracia.png)

![Acurácia por vantagem de jogadores](graficos/acuracia_por_vantagem.png)

O limite de ~72% vem da informação disponível, não do modelo: cerca de 55% das fotos do teste são de momentos com todos os jogadores vivos, em que o resultado é realmente incerto. Com 2 ou mais jogadores de vantagem, a acurácia passa de 90%.

### 5. O que o modelo usa
Importância por permutação em grupo (queda na acurácia ao embaralhar cada grupo de colunas no teste):

![Importância das variáveis](graficos/importancia_variaveis.png)

Armadura + capacete domina, provavelmente por resumir o poder de compra do time (round completo x econômico). Vida e jogadores vivos aparecem abaixo do esperado porque são correlacionados: ao embaralhar um, o modelo compensa com o outro.

### 6. Calibração
Quando o modelo diz X%, o CT vence perto de X% das vezes (desvio máximo de 6 pontos por faixa):

![Calibração](graficos/calibracao.png)

### 7. Demonstração
`passo6_demonstracao.py` permite descrever uma situação e obter a probabilidade de vitória:

![E se os CTs fossem morrendo](graficos/e_se_cts_morrendo.png)

### 8. Interface de placar
A pasta `interface/` tem duas páginas no estilo de um placar de partida, que abrem direto no navegador (sem servidor):

- **`simulador.html`**: o usuário monta um momento do round (placar, tempo, bomba, mapa e, para cada time, jogadores vivos, vida, colete, capacetes, kits, armas e granadas) e vê a chance de vitória de cada lado.
- **`placar.html`**: percorre 150 rodadas reais do conjunto de teste, foto a foto, com as probabilidades do modelo final.

O simulador não pede dinheiro nem tem a foto anterior do round, então usa uma versão do modelo final treinada **sem as colunas de dinheiro e sem os atributos de momento**. No teste, ela acerta 71,2% (55% no período de compra e 74% com o round em andamento), contra 71,8% do modelo completo. Para o uso no simulador, ela é treinada com todos os dados, como no passo 6. As árvores são exportadas para JavaScript e avaliadas no próprio navegador; em 300 casos do teste, a diferença para o Python ficou abaixo de 0,000001.

A base só tem totais por time, então a divisão entre os jogadores mostrada na tabela é **simulada** e não muda a probabilidade:

- os jogadores morrem na ordem 2, 4, 1, 5, 3;
- a vida é dividida igualmente entre os vivos (o dano é dividido e arredondado para cima);
- o colete também é dividido igualmente; se cada um ficaria com mais de 0 e até 80, o máximo de jogadores fica com 100 e o resto vai para um único jogador;
- armas (uma por jogador, pistola só para quem ficou sem arma principal), granadas (até 4 por jogador, no limite do jogo), capacetes, kits e quem recebe o colete são sorteados.

Para regerar os dados das páginas:

```
.\.venv\Scripts\python.exe passo11_interface.py
.\.venv\Scripts\python.exe passo12_modelo_simulador.py
```

As logos dos times são as do jogo, usadas apenas neste trabalho acadêmico.

## Fase 2: aprendizado profundo (CNN 1D x GRU)

`passo13_cnn1d_gru.py` trata cada round como uma **série temporal**: para cada foto `t`, a rede recebe as fotos `t−7, ..., t` do mesmo round (só o passado) e estima a probabilidade de vitória do CT.

### Dados e entrada
- Mesma limpeza da fase 1: 106.856 fotos de 15.554 rounds, 111 atributos por foto (mapa em colunas binárias e atributos derivados), padronizados com a média e o desvio do treino.
- Divisão em ordem, sem embaralhar: treino 72.661, validação 12.823 (últimos 15% do treino) e teste 21.372 fotos.
- Entrada: tensor `(lote, 8, 112)`, ou seja, as 8 fotos mais recentes do round com os 111 atributos e um canal de máscara (0 nas posições vazias quando o round tem menos de 8 fotos).
- Saída: um logit; a sigmoide dele é a probabilidade de vitória do CT.

### Redes
- **CNN 1D causal:** duas `Conv1d` de núcleo 3 com preenchimento só à esquerda (a saída em `t` não vê o futuro), ReLU e dropout, e uma camada linear sobre o último instante.
- **GRU:** uma camada `GRU` seguida de dropout e de uma camada linear sobre o estado oculto final.
- **GRU janela 1:** a mesma GRU vendo só a foto atual, para medir o efeito do histórico.

### Treinamento
Perda `BCEWithLogitsLoss` (entropia cruzada binária), otimizador Adam com decaimento de pesos, lotes de 256, até 30 épocas e parada antecipada com paciência 5 sobre a perda de validação, restaurando os pesos da melhor época. Semente 42.

| Hiperparâmetro | Base | Regularizada |
|---|---|---|
| Filtros (CNN) ou unidades (GRU) | 64 | 32 |
| Dropout | 0,2 | 0,5 |
| Taxa de aprendizado | 1e-3 | 3e-4 |
| Decaimento de pesos | 1e-5 | 1e-4 |

A configuração de cada rede foi escolhida só pela perda de validação: a **regularizada para a CNN 1D** e a **base para a GRU**.

### Resultados

| Modelo | Treino | Validação | Teste | Compra | Andamento | Brier |
|---|---|---|---|---|---|---|
| **CNN 1D regularizada** | 74,6% | 70,5% | **71,8%** | 56,1% | 74,1% | 0,173 |
| CNN 1D base | 74,7% | 70,9% | 71,5% | 55,4% | 73,9% | 0,175 |
| **GRU base** | 75,1% | 70,1% | **71,6%** | 56,1% | 74,0% | 0,174 |
| GRU regularizada | 75,4% | 70,7% | 71,4% | 55,7% | 73,7% | 0,176 |
| GRU só com a foto atual | 75,2% | 70,7% | 71,0% | 54,9% | 73,4% | 0,177 |
| Gradient Boosting (fase 1) | – | – | 71,8% | 55,3% | 74,3% | 0,171 |

![Curvas de convergência](graficos_aprendizado_profundo/curvas_convergencia.png)

![Acurácia por posição da foto no round](graficos_aprendizado_profundo/acuracia_por_posicao.png)

- Na configuração base, as redes começam a decorar o treino logo nas primeiras épocas (a GRU passa de 82% no treino na época 7 enquanto a validação cai para 69%); dropout, decaimento de pesos e parada antecipada controlam isso.
- A CNN 1D empatou com o Gradient Boosting em acurácia com cerca de 40% dos parâmetros da GRU (13.921 contra 34.241).
- O histórico do round trouxe só 0,6 ponto (GRU 71,6% contra 71,0% sem histórico), concentrado nas primeiras fotos de cada round: cada foto já resume o estado acumulado do round.
- Os números completos de cada época estão em `graficos_aprendizado_profundo/resultados.json`. O treino em CPU com várias threads não é exatamente determinístico, então uma nova execução pode variar alguns décimos de ponto.

## Limitações e trabalhos futuros

- **O modelo não sabe quem está jogando.** A base não tem nome dos times, data nem ID da partida, então não é possível incluir força ou ranking dos times. É a maior limitação, especialmente no período de compra (55%).
- **Não há posição dos jogadores.** Trabalhos acadêmicos usam a posição de cada jogador no mapa, com redes neurais em grafo. Isso exigiria montar uma base nova a partir das demos das partidas.
- **Preços de equipamento aproximados.** Os preços usados em `passo1_preparacao.py` são aproximações e variaram entre atualizações do jogo.
- **Cenários inventados podem extrapolar.** Combinações raras na base (como dinheiro zero para os dois times) produzem probabilidades menos confiáveis.
- **Sem comparação com modelos comerciais.** Não é possível comparar com casas de aposta sem as odds dos mesmos momentos dos mesmos rounds.

## Referências

**Dados**
- Lillelund, C. *CS:GO Round Winner Classification.* Kaggle. https://www.kaggle.com/datasets/christianlillelund/csgo-round-winner-classification

**Arquiteturas e treinamento**
- Cho, K. et al. *Learning phrase representations using RNN encoder-decoder for statistical machine translation.* EMNLP, 2014. arXiv:1406.1078.
- Hochreiter, S.; Schmidhuber, J. *Long short-term memory.* Neural Computation, 9(8), 1997.
- Bai, S.; Kolter, J. Z.; Koltun, V. *An empirical evaluation of generic convolutional and recurrent networks for sequence modeling.* arXiv:1803.01271, 2018.
- Kingma, D. P.; Ba, J. *Adam: a method for stochastic optimization.* ICLR, 2015. arXiv:1412.6980.
- Srivastava, N. et al. *Dropout: a simple way to prevent neural networks from overfitting.* JMLR, 15, 2014.
- Prechelt, L. *Early stopping — but when?* In: Neural Networks: Tricks of the Trade. Springer, 1998.

**Dados tabulares e CS:GO**
- Grinsztajn, L.; Oyallon, E.; Varoquaux, G. *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022 (Datasets and Benchmarks). arXiv:2207.08815.
- Shwartz-Ziv, R.; Armon, A. *Tabular data: Deep learning is not all you need.* Information Fusion, v. 81, 2022. arXiv:2106.03253.
- *Graph Neural Networks to Predict Sports Outcomes.* arXiv:2207.14124, 2022.
- *ESTA: An Esports Trajectory and Action Dataset.* arXiv:2209.09861, 2022.
- *Valuing Player Actions in Counter-Strike: Global Offensive.* arXiv:2011.01324, 2020.

**Software**
- PyTorch (documentação de `Conv1d`, `GRU`, `BCEWithLogitsLoss` e `Adam`): https://pytorch.org/docs/
- scikit-learn: https://scikit-learn.org/
- pandas, NumPy e Matplotlib.

**Uso de IA**
- O assistente Claude (Anthropic) foi usado para ajudar a escrever o código, o relatório e a apresentação. Todos os números foram obtidos executando o código deste repositório.

A lista completa, com a função de cada referência no trabalho, está no relatório.
