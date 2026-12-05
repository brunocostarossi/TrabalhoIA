# Previsão do vencedor de rounds de CS:GO

Projeto da disciplina Introdução ao Aprendizado Profundo (2026-2). Equipe: Bruno Costa Rossi (trabalho individual). Objetivo: dado o estado de um round de CS:GO em um momento qualquer (tempo restante, jogadores vivos, vida, equipamento, bomba...), prever qual time vai vencer o round, Contra-Terroristas (CT) ou Terroristas (T), e com qual probabilidade.

O projeto tem duas fases:

1. **Modelos clássicos** (passos 1 a 12): limpeza da base, comparação de modelos, Gradient Boosting como modelo final, calibração e uma interface de placar.
2. **Aprendizado profundo** (passo 13): o round tratado como série temporal, com uma **CNN 1D causal** e uma **GRU** em PyTorch, comparadas com o Gradient Boosting.

**Resultado (versão final do passo 13):** com 5 sementes por rede, a CNN 1D, a GRU e o Gradient Boosting ficaram empatados entre 70,7% e 71,0% de acurácia em dados nunca vistos; chutar sempre a classe mais frequente acerta 50,8%. As probabilidades estão bem calibradas: Brier score de 0,175 a 0,179, contra 0,250 do chute. Ver a sequência de fotos do round não trouxe ganho mensurável em relação a olhar só a foto atual.

## Dados

[CS:GO Round Winner Classification](https://www.kaggle.com/datasets/christianlillelund/csgo-round-winner-classification), de Christian Lillelund (Kaggle). O arquivo `csgo_round_snapshots.csv` está incluído no repositório. Licença: **CC0: Public Domain** (página do Kaggle, consultada em 04/12/2026). Segundo a descrição da base, as fotos vêm de cerca de 700 demos de torneios de alto nível de 2019 e 2020, publicadas originalmente pela Skybox.

- 122.410 linhas e 97 colunas, sem valores faltantes.
- Cada linha é uma **foto** de um round em um momento (a cada ~20 s), não um round inteiro. Um mesmo round aparece várias vezes, em ordem.
- O alvo é `round_winner` (`CT` ou `T`).

## Como rodar

Python 3.14. Na pasta do projeto, no Windows:

```
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe passo13_cnn1d_gru_v2.py
```

No Linux ou no macOS:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python passo13_cnn1d_gru_v2.py
```

O `requirements.txt` fixa as versões usadas: pandas 3.1.0, NumPy 2.5.4, scikit-learn 1.9.1, Matplotlib 3.11.2, PyTorch 2.15.0 (CPU) e, para o notebook, `ipykernel`. O `torch` só é necessário para o passo 13. O passo 13 completo (5 sementes de cada rede) levou cerca de 14 minutos num AMD Ryzen 5 5500.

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
| `passo13_cnn1d_gru_v2.py` | **Aprendizado profundo (versão final):** CNN 1D causal e GRU em PyTorch sobre janelas de 8 fotos do mesmo round, 5 sementes, intervalos de confiança e referências; gera `graficos_aprendizado_profundo_v2/` |
| `passo13_cnn1d_gru_v2.ipynb` | O mesmo passo 13 (versão final) em notebook, já executado, com as saídas |
| `passo13_cnn1d_gru.py` e `.ipynb` | Primeira versão do passo 13, mantida para mostrar a evolução; tem o erro na separação dos rounds descrito na fase 2 |
| `requirements.txt` | Versões das bibliotecas usadas |
| `interface/` | Páginas do placar: o simulador (montar um cenário) e `placar.html` (rodadas reais). Veja na seção 8 qual arquivo do simulador abrir |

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

> **Correção posterior:** a regra `time_left > 170` não encontra o início de cerca de 17% dos rounds (partidas em que a 1ª foto da compra marca cerca de 167 s). A versão final do passo 13 separa os rounds pela mudança de placar ou de mapa e corrige esses casos. Os números da fase 1 foram mantidos como estavam, com a regra antiga.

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

- **`simulador.html`**: o usuário monta um momento do round (placar, tempo, bomba, mapa e, para cada time, jogadores vivos, vida, colete, capacetes, kits, armas e granadas) e vê a chance de vitória de cada lado. Em estados extremos, em que o modelo erra por falta de exemplos, a chance segue a regra do jogo ou a taxa observada na base (código em `regras_extremas.js`):
  1. todos os CTs mortos: 0% para o CT;
  2. todos os Ts mortos sem bomba: 100% para o CT;
  3. todos os Ts mortos com a bomba plantada: taxa da base por faixa de tempo, com e sem kit de desarme;
  4. os dois times vivos, sem bomba e com menos de 6 s: transição entre a taxa da base (16 vitórias do CT em 17 fotos com até 3 s) e o modelo;
  5. bomba plantada sem tempo para desarmar: taxa da base (3 em 401 fotos com kit, 1 em 943 sem kit).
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

`passo13_cnn1d_gru_v2.py` trata cada round como uma **série temporal**: para cada foto `t`, a rede recebe as fotos `t−7, ..., t` do mesmo round (só o passado) e estima a probabilidade de vitória do CT.

### Correção em relação à primeira versão
A primeira versão (`passo13_cnn1d_gru.py`) usava a regra `time_left > 170` da fase 1 para achar o início dos rounds. Uma revisão mostrou que ela não encontrava o início de 17% dos rounds (15.554 detectados contra 18.703 reais): a foto com o rótulo do round anterior continuava na base, e as janelas de 8 fotos atravessavam rounds diferentes. Os modelos acertavam mais de 90% dessas fotos, porque o dinheiro e o equipamento revelam quem venceu o round anterior. A versão final separa os rounds pela mudança de placar ou de mapa, corta treino, validação e teste no limite de um round e treina cada rede com 5 sementes.

### Dados e entrada
- 103.707 fotos de 18.703 rounds depois da limpeza, nenhum round com mais de um vencedor; 111 atributos por foto (mapa em colunas binárias e atributos derivados), padronizados com a média e o desvio do treino.
- Divisão em ordem, sem embaralhar, com cada corte no início de um round: treino 70.526, validação 12.444 (últimos ~15% do treino) e teste 20.737 fotos. O CT vence 48,4%, 48,5% e 49,2% das fotos.
- Entrada: tensor `(lote, 8, 112)`, ou seja, as 8 fotos mais recentes do round com os 111 atributos e um canal de máscara (0 nas posições vazias quando o round tem menos de 8 fotos).
- Saída: um logit; a sigmoide dele é a probabilidade de vitória do CT.

### Redes
- **CNN 1D causal:** duas `Conv1d` de núcleo 3 com preenchimento só à esquerda (a saída em `t` não vê o futuro), ReLU e dropout, e uma camada linear sobre o último instante. A saída usa as 5 fotos mais recentes.
- **CNN 1D dilatada:** a mesma CNN com dilatação 2 na segunda camada, que usa 7 fotos.
- **GRU:** uma camada `GRU` seguida de dropout e de uma camada linear sobre o estado oculto final; lê as 8 fotos.
- **GRU janela 1:** a mesma GRU vendo só a foto atual, para medir o efeito do histórico.
- **Gradient Boosting:** só com a foto atual e com os atributos de variação em relação à foto anterior (fase 1), treinado só com o treino, como as redes.

### Treinamento
Perda `BCEWithLogitsLoss` (entropia cruzada binária), otimizador Adam com `weight_decay` (penalidade L2), lotes de 256, até 30 épocas e parada antecipada com paciência 5 sobre a perda de validação, restaurando os pesos da melhor época. Cada configuração foi treinada com as sementes 42, 1, 2, 3 e 4.

| Hiperparâmetro | Base | Regularizada |
|---|---|---|
| Filtros (CNN) ou unidades (GRU) | 64 | 32 |
| Dropout | 0,2 | 0,5 |
| Taxa de aprendizado | 1e-3 | 3e-4 |
| Decaimento de pesos (L2) | 1e-5 | 1e-4 |

A configuração de cada rede foi escolhida só pela média da perda de validação: a **base** para a CNN 1D (empate com a regularizada: 0,5107 contra 0,5111) e para a GRU (0,5062 contra 0,5083).

### Resultados (teste; redes: média ± desvio de 5 sementes)

| Modelo | Treino | Validação | Teste | Compra | Andamento | Brier | AUC |
|---|---|---|---|---|---|---|---|
| **CNN 1D base** | 73,9% | 70,8% | 70,7% ± 0,3 | 55,2% | 74,0% | 0,178 | 0,803 |
| CNN 1D regularizada | 73,9% | 70,9% | 71,0% ± 0,2 | 55,6% | 74,2% | 0,177 | 0,805 |
| CNN 1D dilatada | 74,0% | 70,8% | 70,7% ± 0,3 | 55,5% | 73,9% | 0,178 | 0,804 |
| **GRU base** | 74,4% | 71,3% | 70,8% ± 0,4 | 55,7% | 74,0% | 0,179 | 0,802 |
| GRU regularizada | 74,4% | 71,0% | 71,0% ± 0,2 | 55,7% | 74,2% | 0,178 | 0,804 |
| GRU só com a foto atual | 74,9% | 71,1% | 70,8% ± 0,5 | 55,6% | 74,0% | 0,178 | 0,804 |
| GB só com a foto atual | 78,8% | 71,8% | 70,3% | 54,2% | 73,6% | 0,175 | 0,806 |
| GB com a foto anterior | 78,7% | 71,7% | 70,8% | 54,1% | 74,3% | 0,175 | 0,808 |
| Chute da classe majoritária | – | – | 50,8% | 47,9% | 51,4% | 0,250 | – |

"Compra" são as fotos do período de compra (`time_left` acima de 115 s, 17% do teste).

![Curvas de convergência](graficos_aprendizado_profundo_v2/curvas_convergencia.png)

![Acurácia por posição da foto no round](graficos_aprendizado_profundo_v2/acuracia_por_posicao.png)

- **Nenhuma diferença entre os modelos é maior que o ruído.** Intervalos de confiança de 95% por bootstrap agrupado por round: GRU com histórico − GRU sem histórico = +0,01 ponto percentual (−0,36 a +0,41); CNN base − GRU base = −0,11 (−0,48 a +0,24); CNN base − Gradient Boosting = −0,04 (−0,82 a +0,73).
- **O histórico não ajudou:** a GRU com 8 fotos e a GRU só com a foto atual acertaram 70,8%, e a CNN dilatada (7 fotos) empatou com a CNN de 5 fotos. Cada foto já resume o estado acumulado do round.
- Na configuração base, as redes começam a decorar o treino logo nas primeiras épocas (a GRU chega a 81% no treino na época 8 enquanto a validação cai para 68%); dropout, decaimento de pesos e parada antecipada controlam isso.
- O Gradient Boosting teve probabilidades um pouco melhores (Brier 0,175 contra 0,177 a 0,179), como costuma acontecer em dados tabulares.
- Os números completos estão em `graficos_aprendizado_profundo_v2/resultados.json` e `tabela_resultados.csv`. O treino em CPU com várias threads não é exatamente determinístico, então uma nova execução pode variar alguns décimos de ponto.

## Limitações e trabalhos futuros

- **O modelo não sabe quem está jogando.** A base não tem nome dos times, data nem ID da partida, então não é possível incluir força ou ranking dos times. É a maior limitação, especialmente no período de compra (55%).
- **Não há posição dos jogadores.** Trabalhos acadêmicos usam a posição de cada jogador no mapa, com redes neurais em grafo. Isso exigiria montar uma base nova a partir das demos das partidas.
- **Preços de equipamento aproximados.** Os preços usados em `passo1_preparacao.py` são aproximações e variaram entre atualizações do jogo.
- **Cenários inventados podem extrapolar.** Combinações raras na base (como dinheiro zero para os dois times) produzem probabilidades menos confiáveis.
- **Sem comparação com modelos comerciais.** Não é possível comparar com casas de aposta sem as odds dos mesmos momentos dos mesmos rounds.

## Referências

**Dados e regras do jogo**
- Lillelund, C. *CS:GO Round Winner Classification.* Kaggle, versão 3, 2020. Licença CC0. https://www.kaggle.com/datasets/christianlillelund/csgo-round-winner-classification
- Counter-Strike Wiki (Fandom). *Bomb Defusal.* https://counterstrike.fandom.com/wiki/Bomb_Defusal

**Arquiteturas e treinamento**
- Cho, K. et al. *Learning phrase representations using RNN encoder-decoder for statistical machine translation.* EMNLP, 2014, p. 1724–1734. arXiv:1406.1078.
- Hochreiter, S.; Schmidhuber, J. *Long short-term memory.* Neural Computation, 9(8):1735–1780, 1997.
- Chung, J. et al. *Empirical evaluation of gated recurrent neural networks on sequence modeling.* arXiv:1412.3555, 2014.
- Bai, S.; Kolter, J. Z.; Koltun, V. *An empirical evaluation of generic convolutional and recurrent networks for sequence modeling.* arXiv:1803.01271, 2018.
- Kingma, D. P.; Ba, J. *Adam: a method for stochastic optimization.* ICLR, 2015. arXiv:1412.6980.
- Loshchilov, I.; Hutter, F. *Decoupled weight decay regularization.* ICLR, 2019. arXiv:1711.05101.
- Srivastava, N. et al. *Dropout: a simple way to prevent neural networks from overfitting.* JMLR, 15(56):1929–1958, 2014.
- Prechelt, L. *Early stopping — but when?* In: Neural Networks: Tricks of the Trade. Springer, 1998, p. 55–69.
- Efron, B.; Tibshirani, R. J. *An Introduction to the Bootstrap.* Chapman & Hall, 1993.

**Dados tabulares, probabilidade de vitória e CS:GO**
- Grinsztajn, L.; Oyallon, E.; Varoquaux, G. *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022 (Datasets and Benchmarks). arXiv:2207.08815.
- Shwartz-Ziv, R.; Armon, A. *Tabular data: Deep learning is not all you need.* Information Fusion, 81:84–90, 2022. arXiv:2106.03253.
- Lock, D.; Nettleton, D. *Using random forests to estimate win probability before each play of an NFL game.* Journal of Quantitative Analysis in Sports, 10(2):197–205, 2014.
- Xenopoulos, P.; Doraiswamy, H.; Silva, C. *Valuing player actions in Counter-Strike: Global Offensive.* IEEE Big Data, 2020. arXiv:2011.01324.
- Xenopoulos, P.; Coelho, B.; Silva, C. *Optimal team economic decisions in Counter-Strike.* arXiv:2109.12990, 2021.
- Xenopoulos, P.; Silva, C. *Graph neural networks to predict sports outcomes.* IEEE Big Data, 2021. arXiv:2207.14124.
- Xenopoulos, P.; Silva, C. *ESTA: an esports trajectory and action dataset.* arXiv:2209.09861, 2022.

**Software**
- PyTorch 2.15.0 (Paszke et al., NeurIPS 2019); documentação de `Conv1d`, `GRU`, `BCEWithLogitsLoss` e `Adam`: https://pytorch.org/docs/
- scikit-learn 1.9.1 (Pedregosa et al., JMLR 12:2825–2830, 2011): https://scikit-learn.org/
- NumPy (Harris et al., Nature 585, 2020), pandas (McKinney, SciPy 2010) e Matplotlib (Hunter, CiSE 9(3), 2007).

**Uso de IA**
- O assistente Claude (Anthropic), modelo Claude Opus 5.5, usado por meio do Claude Code em novembro e dezembro de 2026, ajudou a escrever o código, a revisar a preparação dos dados (onde foi encontrado o erro na separação dos rounds), o relatório e a apresentação. Todos os números foram obtidos executando o código deste repositório.

A lista completa, com a função de cada referência no trabalho, está no relatório.
