# %% [markdown]
# # Passo 13: CNN 1D x GRU para prever o vencedor do round
#
# Cada round de CS:GO aparece no CSV como uma **sequência de fotos** (uma a cada ~20 s).
# Até o passo 12, cada foto era tratada sozinha. Aqui a rede recebe a foto atual **e as
# fotos anteriores do mesmo round** (janela de até 8 fotos) e prevê quem vence (CT = 1, T = 0).
#
# Comparamos duas arquiteturas para séries temporais:
# - **CNN 1D causal**: filtros que deslizam no tempo e só olham o passado;
# - **GRU** (rede recorrente): lê as fotos em ordem e guarda um estado oculto.
#
# A referência é o Gradient Boosting do passo 7, treinado e testado na mesma divisão.

# %%
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier

from passo1_preparacao import marcar_rounds, limpar_rotulos, criar_atributos, criar_atributos_momento

SEMENTE = 42
JANELA = 8           # quantas fotos do round a rede vê (a atual + até 7 anteriores)
PASTA = "graficos_aprendizado_profundo (rascunho - Claude)"
os.makedirs(PASTA, exist_ok=True)
torch.manual_seed(SEMENTE)
np.random.seed(SEMENTE)
torch.set_num_threads(max(1, os.cpu_count() or 1))

# %% [markdown]
# ## 1. Dados
# Mesma preparação do projeto: rótulos corrigidos (`limpar_rotulos`), mapa em colunas 0/1 e os
# atributos novos de `criar_atributos`. A divisão é **em ordem**, igual a `carregar_dados`:
# primeiros 80% das fotos para treino e últimos 20% para teste. Dentro do treino, os últimos
# 15% viram **validação** (escolha da época e comparação entre redes).

# %%
df = limpar_rotulos(marcar_rounds(pd.read_csv("csgo_round_snapshots.csv")))
round_id = df.pop("round_id").to_numpy()
y = (df.pop("round_winner") == "CT").astype(np.float32).to_numpy()
X = df.copy()
X["bomb_planted"] = X["bomb_planted"].astype(int)
X = pd.get_dummies(X, columns=["map"], dtype=int)
X = criar_atributos(X)
colunas = list(X.columns)
X = X.to_numpy(dtype=np.float32)

n = len(X)
fim_treino_total = int(n * 0.8)              # igual ao train_test_split(test_size=0.2, shuffle=False)
fim_treino = int(fim_treino_total * 0.85)
idx_treino = np.arange(0, fim_treino)
idx_val = np.arange(fim_treino, fim_treino_total)
idx_teste = np.arange(fim_treino_total, n)
print(f"Fotos: {n}  |  atributos por foto: {X.shape[1]}  |  rounds: {len(np.unique(round_id))}")
print(f"Treino: {len(idx_treino)}  Validação: {len(idx_val)}  Teste: {len(idx_teste)}")

# Padronização com média e desvio só do treino (sem olhar validação/teste)
media = X[idx_treino].mean(axis=0)
desvio = X[idx_treino].std(axis=0) + 1e-6
Xp = (X - media) / desvio

# %% [markdown]
# ## 2. Representação da entrada: janelas por round
# Para cada foto *t*, a entrada é uma matriz `JANELA x atributos` com as fotos *t-7 ... t* do
# **mesmo round**. Quando o round tem menos fotos anteriores, o início é preenchido com zeros e um
# canal extra (`mascara`) vale 0 nessas posições e 1 nas fotos reais. A saída é um número
# (logit); a sigmoide dele é a probabilidade de vitória do CT.

# %%
def montar_janelas(Xp, round_id, janela):
    n, f = Xp.shape
    saida = np.zeros((n, janela, f + 1), dtype=np.float32)
    # posição da foto dentro do seu round (0 = primeira foto do round)
    inicio_round = np.r_[True, round_id[1:] != round_id[:-1]]
    pos = np.arange(n) - np.maximum.accumulate(np.where(inicio_round, np.arange(n), 0))
    for k in range(janela):           # k = quantas fotos para trás
        validos = pos >= k
        origem = np.arange(n)[validos] - k
        saida[validos, janela - 1 - k, :f] = Xp[origem]
        saida[validos, janela - 1 - k, f] = 1.0
    return saida, pos

S, posicao = montar_janelas(Xp, round_id, JANELA)
print("Formato da entrada:", S.shape, "(fotos, tempo, atributos + máscara)")

# %% [markdown]
# ## 3. Arquiteturas
# **CNN 1D causal**: 2 camadas `Conv1d` (64 filtros, núcleo 3, preenchimento só à esquerda,
# então a saída no instante *t* depende apenas de *t, t-1, t-2...*), ReLU e dropout; usamos a
# saída do último instante e uma camada linear. Campo receptivo: 5 fotos.
#
# **GRU**: 1 camada recorrente com 64 unidades; o estado oculto final passa por dropout e uma
# camada linear.
#
# Ambas: perda `BCEWithLogitsLoss` (entropia cruzada binária), otimizador Adam, lotes de 256,
# até 30 épocas com parada antecipada (paciência 5) pela perda de validação; guardamos os pesos
# da melhor época. Testamos duas configurações de hiperparâmetros por arquitetura:
# - **base**: 64 filtros/unidades, dropout 0,2, taxa 1e-3, decaimento de pesos 1e-5;
# - **regularizada**: 32 filtros/unidades, dropout 0,5, taxa 3e-4, decaimento de pesos 1e-4.
#
# A escolha entre elas é feita **só pela perda de validação**.

# %%
class CNN1DCausal(nn.Module):
    def __init__(self, entradas, canais=64, nucleo=3, dropout=0.2):
        super().__init__()
        self.pad = nucleo - 1
        self.conv1 = nn.Conv1d(entradas, canais, nucleo)
        self.conv2 = nn.Conv1d(canais, canais, nucleo)
        self.drop = nn.Dropout(dropout)
        self.saida = nn.Linear(canais, 1)

    def forward(self, x):                 # x: (lote, tempo, atributos)
        h = x.transpose(1, 2)             # Conv1d espera (lote, canais, tempo)
        h = torch.relu(self.conv1(nn.functional.pad(h, (self.pad, 0))))
        h = self.drop(h)
        h = torch.relu(self.conv2(nn.functional.pad(h, (self.pad, 0))))
        h = self.drop(h[:, :, -1])        # só o último instante (a foto atual)
        return self.saida(h).squeeze(1)


class GRUClassificador(nn.Module):
    def __init__(self, entradas, oculto=64, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(entradas, oculto, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.saida = nn.Linear(oculto, 1)

    def forward(self, x):
        _, h = self.gru(x)                # h: (1, lote, oculto), estado após a última foto
        return self.saida(self.drop(h[-1])).squeeze(1)

# %% [markdown]
# ## 4. Treinamento

# %%
HIPER = dict(lote=256, epocas=30, paciencia=5, janela=JANELA, semente=SEMENTE)
CONFIGS = {
    "base": dict(largura=64, dropout=0.2, taxa=1e-3, decaimento=1e-5),
    "regularizada": dict(largura=32, dropout=0.5, taxa=3e-4, decaimento=1e-4),
}


def avaliar(modelo, dados, alvo, lote=4096):
    modelo.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(dados), lote):
            probs.append(torch.sigmoid(modelo(torch.from_numpy(dados[i:i + lote]))).numpy())
    p = np.concatenate(probs)
    eps = 1e-7
    perda = -np.mean(alvo * np.log(p + eps) + (1 - alvo) * np.log(1 - p + eps))
    return dict(perda=float(perda), acuracia=float(np.mean((p > 0.5) == alvo)),
                brier=float(np.mean((p - alvo) ** 2))), p


def treinar(nome, construir, cfg, janela):
    torch.manual_seed(SEMENTE)
    np.random.seed(SEMENTE)
    modelo = construir(cfg)
    corte = slice(JANELA - janela, JANELA)       # janela menor = últimas fotos da janela completa
    Xtr, Xva = S[idx_treino][:, corte], S[idx_val][:, corte]
    ytr, yva = y[idx_treino], y[idx_val]
    otim = torch.optim.Adam(modelo.parameters(), lr=cfg["taxa"], weight_decay=cfg["decaimento"])
    perda_fn = nn.BCEWithLogitsLoss()
    historico, melhor, sem_melhora, melhor_estado = [], np.inf, 0, None
    inicio = time.time()
    for epoca in range(1, HIPER["epocas"] + 1):
        modelo.train()
        ordem = np.random.permutation(len(Xtr))      # embaralha só a ordem dos lotes do treino
        for i in range(0, len(ordem), HIPER["lote"]):
            b = ordem[i:i + HIPER["lote"]]
            otim.zero_grad()
            perda = perda_fn(modelo(torch.from_numpy(Xtr[b])), torch.from_numpy(ytr[b]))
            perda.backward()
            otim.step()
        m_tr, _ = avaliar(modelo, Xtr, ytr)
        m_va, _ = avaliar(modelo, Xva, yva)
        historico.append(dict(epoca=epoca, treino=m_tr, validacao=m_va))
        print(f"{nome:14s} época {epoca:2d}  perda treino {m_tr['perda']:.4f}  val {m_va['perda']:.4f}"
              f"  acc treino {m_tr['acuracia']:.4f}  val {m_va['acuracia']:.4f}")
        if m_va["perda"] < melhor - 1e-4:
            melhor, sem_melhora = m_va["perda"], 0
            melhor_estado = {k: v.clone() for k, v in modelo.state_dict().items()}
        else:
            sem_melhora += 1
            if sem_melhora >= HIPER["paciencia"]:
                break
    modelo.load_state_dict(melhor_estado)
    melhor_epoca = int(np.argmin([h["validacao"]["perda"] for h in historico]) + 1)
    return dict(nome=nome, janela=janela, config=cfg, historico=historico, melhor_epoca=melhor_epoca,
                melhor_perda_val=float(historico[melhor_epoca - 1]["validacao"]["perda"]),
                parametros=sum(p.numel() for p in modelo.parameters()),
                segundos=round(time.time() - inicio, 1)), modelo


F = S.shape[2]
ARQUITETURAS = {
    "CNN 1D": lambda c: CNN1DCausal(F, canais=c["largura"], dropout=c["dropout"]),
    "GRU": lambda c: GRUClassificador(F, oculto=c["largura"], dropout=c["dropout"]),
}
resultados, modelos, escolhida = {}, {}, {}
for arq, construir in ARQUITETURAS.items():
    for nome_cfg, cfg in CONFIGS.items():
        nome = f"{arq} {nome_cfg}"
        resultados[nome], modelos[nome] = treinar(nome, construir, cfg, JANELA)
    escolhida[arq] = min((n for n in resultados if n.startswith(arq)),
                         key=lambda n: resultados[n]["melhor_perda_val"])
    print(f"--> {arq}: configuração escolhida pela validação = {escolhida[arq]}")

# Ablação: a melhor GRU, mas vendo só a foto atual (janela 1) - mede o ganho do histórico
cfg_gru = resultados[escolhida["GRU"]]["config"]
nome = "GRU janela 1"
resultados[nome], modelos[nome] = treinar(nome, ARQUITETURAS["GRU"], cfg_gru, 1)

# %% [markdown]
# ## 5. Curvas de convergência

# %%
# Linhas tracejadas = treino; contínuas = validação; o ponto marca a época escolhida.
fig, eixos = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for linha_eixos, arq in zip(eixos, ARQUITETURAS):
    for nome_cfg in CONFIGS:
        info = resultados[f"{arq} {nome_cfg}"]
        ep = [h["epoca"] for h in info["historico"]]
        for eixo, chave in zip(linha_eixos, ["perda", "acuracia"]):
            l, = eixo.plot(ep, [h["treino"][chave] for h in info["historico"]], "--", label=f"{nome_cfg} (treino)")
            val = [h["validacao"][chave] for h in info["historico"]]
            eixo.plot(ep, val, "-", color=l.get_color(), label=f"{nome_cfg} (validação)")
            eixo.plot(info["melhor_epoca"], val[info["melhor_epoca"] - 1], "o", color=l.get_color())
    linha_eixos[0].set_title(f"{arq}: perda (entropia cruzada)")
    linha_eixos[1].set_title(f"{arq}: acurácia")
    linha_eixos[1].legend(fontsize=8)
for eixo in eixos.ravel():
    eixo.grid(alpha=0.3)
for eixo in eixos[1]:
    eixo.set_xlabel("Época")
fig.tight_layout()
fig.savefig(f"{PASTA}/curvas_convergencia.png", dpi=120)
print("Salvo:", f"{PASTA}/curvas_convergencia.png")

# %% [markdown]
# ## 6. Referência: Gradient Boosting na mesma divisão
# Mesmos atributos do passo 7 (novos + momento), treinado em treino+validação como no passo 7.

# %%
Xdf = pd.DataFrame(X, columns=colunas)
Xgb = criar_atributos_momento(Xdf, pd.Series(round_id)).to_numpy()
gb = HistGradientBoostingClassifier(random_state=SEMENTE).fit(Xgb[:fim_treino_total], y[:fim_treino_total])
p_gb = gb.predict_proba(Xgb[idx_teste])[:, 1]

# %% [markdown]
# ## 7. Teste final (uma única vez)
# As redes usam os pesos da melhor época na validação. Também separamos o teste em período de
# compra (`time_left > 170`) e round em andamento, como no passo 7.

# %%
yte = y[idx_teste]
compra = X[idx_teste, colunas.index("time_left")] > 170
tabela = []


def linha(nome, p, extra):
    acerto = (p > 0.5) == yte
    tabela.append(dict(modelo=nome, acuracia=float(acerto.mean()), brier=float(np.mean((p - yte) ** 2)),
                       compra=float(acerto[compra].mean()), andamento=float(acerto[~compra].mean()), **extra))


for nome, modelo in modelos.items():
    info = resultados[nome]
    corte = slice(JANELA - info["janela"], JANELA)
    m_te, p = avaliar(modelo, S[idx_teste][:, corte], yte)
    h = info["historico"][info["melhor_epoca"] - 1]
    info["teste"] = m_te
    linha(nome, p, dict(acc_treino=h["treino"]["acuracia"], acc_validacao=h["validacao"]["acuracia"],
                        perda_val=info["melhor_perda_val"], melhor_epoca=info["melhor_epoca"],
                        parametros=info["parametros"], escolhida=nome in escolhida.values()))
linha("Gradient Boosting (passo 7)", p_gb, {})

tabela = pd.DataFrame(tabela)
pd.set_option("display.width", 200)
print(tabela.round(4).to_string(index=False))

# Acurácia por posição da foto dentro do round (quanto histórico a rede tinha)
pos_te = np.minimum(posicao[idx_teste], 7)
fig, eixo = plt.subplots(figsize=(7, 4))
for nome in list(escolhida.values()) + ["GRU janela 1"]:
    modelo = modelos[nome]
    corte = slice(JANELA - resultados[nome]["janela"], JANELA)
    _, p = avaliar(modelo, S[idx_teste][:, corte], yte)
    eixo.plot(range(8), [np.mean(((p > 0.5) == yte)[pos_te == k]) for k in range(8)], "o-", label=nome)
eixo.plot(range(8), [np.mean(((p_gb > 0.5) == yte)[pos_te == k]) for k in range(8)], "s--", label="Gradient Boosting")
eixo.set_xticks(range(8), ["1ª", "2ª", "3ª", "4ª", "5ª", "6ª", "7ª", "8ª+"])
eixo.set_xlabel("Posição da foto no round")
eixo.set_ylabel("Acurácia no teste")
eixo.grid(alpha=0.3)
eixo.legend()
fig.tight_layout()
fig.savefig(f"{PASTA}/acuracia_por_posicao.png", dpi=120)

with open(f"{PASTA}/resultados.json", "w", encoding="utf-8") as arq:
    json.dump(dict(hiperparametros=HIPER, configs=CONFIGS, escolhida=escolhida, atributos=F, divisao=dict(treino=len(idx_treino), validacao=len(idx_val),
                   teste=len(idx_teste)), redes=resultados, teste=tabela.to_dict(orient="records")),
              arq, ensure_ascii=False, indent=1)
print("Resultados salvos em", f"{PASTA}/resultados.json")
