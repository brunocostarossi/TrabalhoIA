# %% [markdown]
# # Passo 13 (versão 2): CNN 1D x GRU para prever o vencedor do round
#
# Cada round de CS:GO aparece no CSV como uma **sequência de fotos** (uma a cada ~20 s).
# A rede recebe a foto atual **e as fotos anteriores do mesmo round** (janela de até 8 fotos)
# e estima a probabilidade de vitória do CT (CT = 1, T = 0).
#
# Mudanças em relação à versão 1 (`passo13_cnn1d_gru.py`):
# 1. **Rounds separados pela mudança de placar ou de mapa.** A regra antiga (`time_left > 170`)
#    não encontrava o início de ~17% dos rounds (partidas em que a 1ª foto da compra mostra
#    ~167 s). Nesses rounds a 1ª foto, que carrega o rótulo do round anterior, não era removida,
#    e as janelas atravessavam rounds diferentes.
# 2. **A divisão treino/validação/teste corta no limite de um round**, para nenhum round ficar
#    dos dois lados.
# 3. **Padronização segura:** colunas com desvio 0 no treino são divididas por 1 (antes, por 1e-6).
# 4. **Período de compra = `time_left > 115`** (o round dura 115 s, então qualquer valor acima é
#    o período de compra). A regra antiga (`> 170`) perdia a compra de parte das partidas.
# 5. **5 sementes por modelo**, com média e desvio, e intervalos de confiança por bootstrap
#    agrupado por round (fotos do mesmo round não são independentes).
# 6. **Variante dilatada da CNN** (dilatação 2 na 2ª camada): campo receptivo de 7 fotos em vez de 5,
#    para a CNN usar quase toda a janela de 8.
# 7. **Mais referências e métricas:** chute da classe majoritária, Gradient Boosting com e sem
#    histórico, AUC, log loss, matriz de confusão e gráfico de calibração.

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
from sklearn.metrics import roc_auc_score, confusion_matrix

from passo1_preparacao import criar_atributos, criar_atributos_momento

SEMENTES = [42, 1, 2, 3, 4]   # a primeira é usada nas curvas de convergência
JANELA = 8                    # quantas fotos do round a rede vê (a atual + até 7 anteriores)
COMPRA = 115                  # time_left acima disso = período de compra
PASTA = "graficos_aprendizado_profundo_v2 (rascunho - Claude)"
os.makedirs(PASTA, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() or 1))
INICIO = time.time()

# %% [markdown]
# ## 1. Dados e separação dos rounds
# Um round novo começa quando o placar ou o mapa mudam em relação à foto anterior (a cada round,
# um dos times ganha um ponto, então o par de placares sempre muda). A 1ª foto de cada round já
# mostra o placar novo, mas carrega o rótulo do round anterior, e por isso é removida.

# %%
def marcar_rounds_placar(df):
    novo = (df["ct_score"].ne(df["ct_score"].shift()) | df["t_score"].ne(df["t_score"].shift())
            | df["map"].ne(df["map"].shift()))
    df = df.copy()
    df["round_id"] = novo.cumsum()
    df["primeira_foto"] = novo
    return df


def limpar_rotulos_placar(df):
    return df[~df["primeira_foto"]].drop(columns="primeira_foto").reset_index(drop=True)


bruto = pd.read_csv("csgo_round_snapshots.csv")
df = limpar_rotulos_placar(marcar_rounds_placar(bruto))
round_id = df.pop("round_id").to_numpy()
y = (df.pop("round_winner") == "CT").astype(np.float32).to_numpy()

# conferência: depois da limpeza, cada round deve ter um único vencedor
vencedores = pd.Series(y).groupby(round_id).nunique()
print(f"Fotos brutas: {len(bruto)}  |  após limpeza: {len(df)}  |  rounds: {len(vencedores)}"
      f"  |  rounds com mais de um vencedor: {int((vencedores > 1).sum())}")

X = df.copy()
X["bomb_planted"] = X["bomb_planted"].astype(int)
X = pd.get_dummies(X, columns=["map"], dtype=int)
X = criar_atributos(X)
colunas = list(X.columns)
X = X.to_numpy(dtype=np.float32)
time_left = X[:, colunas.index("time_left")]

# %% [markdown]
# ## 2. Divisão em ordem, cortando no limite de um round
# Primeiros ~80% das fotos para treino+validação e últimos ~20% para teste; dentro do treino,
# os últimos ~15% viram validação. Cada corte avança até o início do round seguinte.

# %%
def corte_no_round(rid, i):
    while 0 < i < len(rid) and rid[i] == rid[i - 1]:
        i += 1
    return i


n = len(X)
fim_treino_total = corte_no_round(round_id, int(n * 0.8))
fim_treino = corte_no_round(round_id, int(fim_treino_total * 0.85))
idx_treino = np.arange(0, fim_treino)
idx_val = np.arange(fim_treino, fim_treino_total)
idx_teste = np.arange(fim_treino_total, n)
divisoes = {"treino": idx_treino, "validação": idx_val, "teste": idx_teste}
for nome, idx in divisoes.items():
    print(f"{nome:10s} fotos {len(idx):6d}  rounds {len(np.unique(round_id[idx])):5d}  CT vence {y[idx].mean():.1%}")

# referência trivial: sempre o time que mais vence no treino
majoritaria = float(y[idx_treino].mean() >= 0.5)
acc_majoritaria = float(np.mean(y[idx_teste] == majoritaria))
print(f"Chute da classe majoritária do treino ({'CT' if majoritaria else 'T'}): {acc_majoritaria:.4f} no teste")

# padronização com média e desvio só do treino; colunas constantes no treino ficam divididas por 1
media = X[idx_treino].mean(axis=0)
desvio = X[idx_treino].std(axis=0)
constantes = [c for c, d in zip(colunas, desvio) if d < 1e-8]
desvio = np.where(desvio < 1e-8, 1.0, desvio)
Xp = ((X - media) / desvio).astype(np.float32)
print("Colunas constantes no treino:", constantes)

# %% [markdown]
# ## 3. Representação da entrada: janelas por round
# Para cada foto *t*, a entrada é uma matriz `JANELA x (atributos + 1)` com as fotos *t-7 ... t* do
# **mesmo round**. Quando o round tem menos fotos anteriores, o início é preenchido com zeros e o
# canal extra (máscara) vale 0 nessas posições e 1 nas fotos reais. A saída é um logit; a
# sigmoide dele é a probabilidade de vitória do CT.

# %%
def montar_janelas(Xp, round_id, janela):
    n, f = Xp.shape
    saida = np.zeros((n, janela, f + 1), dtype=np.float32)
    # posição da foto dentro do seu round (0 = primeira foto que sobrou após a limpeza)
    inicio_round = np.r_[True, round_id[1:] != round_id[:-1]]
    pos = np.arange(n) - np.maximum.accumulate(np.where(inicio_round, np.arange(n), 0))
    for k in range(janela):                    # k = quantas fotos para trás
        validos = pos >= k
        origem = np.arange(n)[validos] - k
        saida[validos, janela - 1 - k, :f] = Xp[origem]
        saida[validos, janela - 1 - k, f] = 1.0
    return saida, pos


S, posicao = montar_janelas(Xp, round_id, JANELA)
print("Formato da entrada:", S.shape, "(fotos, tempo, atributos + máscara)")

# %% [markdown]
# ## 4. Arquiteturas
# **CNN 1D causal:** duas `Conv1d` de núcleo 3 com preenchimento só à esquerda (a saída no instante
# *t* depende apenas de *t, t-1, ...*), ReLU e dropout; a saída do último instante passa por uma
# camada linear. Com dilatação 1 o campo receptivo é de 5 fotos; com dilatação 2 na segunda camada,
# de 7 fotos.
#
# **GRU:** uma camada recorrente; o estado oculto após a última foto passa por dropout e uma
# camada linear.

# %%
class CNN1DCausal(nn.Module):
    def __init__(self, entradas, canais=64, nucleo=3, dropout=0.2, dilatacao=1):
        super().__init__()
        self.pad1 = nucleo - 1
        self.pad2 = (nucleo - 1) * dilatacao
        self.conv1 = nn.Conv1d(entradas, canais, nucleo)
        self.conv2 = nn.Conv1d(canais, canais, nucleo, dilation=dilatacao)
        self.drop = nn.Dropout(dropout)
        self.saida = nn.Linear(canais, 1)

    def forward(self, x):                      # x: (lote, tempo, atributos)
        h = x.transpose(1, 2)                  # Conv1d espera (lote, canais, tempo)
        h = torch.relu(self.conv1(nn.functional.pad(h, (self.pad1, 0))))
        h = self.drop(h)
        h = torch.relu(self.conv2(nn.functional.pad(h, (self.pad2, 0))))
        h = self.drop(h[:, :, -1])             # só o último instante (a foto atual)
        return self.saida(h).squeeze(1)


class GRUClassificador(nn.Module):
    def __init__(self, entradas, oculto=64, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(entradas, oculto, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.saida = nn.Linear(oculto, 1)

    def forward(self, x):
        _, h = self.gru(x)                     # h: (1, lote, oculto), estado após a última foto
        return self.saida(self.drop(h[-1])).squeeze(1)


F = S.shape[2]
ARQUITETURAS = {
    "CNN 1D": lambda c: CNN1DCausal(F, canais=c["largura"], dropout=c["dropout"]),
    "GRU": lambda c: GRUClassificador(F, oculto=c["largura"], dropout=c["dropout"]),
}

# %% [markdown]
# ## 5. Treinamento
# Perda `BCEWithLogitsLoss` (entropia cruzada binária), Adam com `weight_decay` (penalidade L2
# somada ao gradiente), lotes de 256, até 30 épocas e parada antecipada com paciência 5 pela perda
# de validação, restaurando os pesos da melhor época. Cada configuração é treinada com 5 sementes,
# e a configuração de cada arquitetura é escolhida pela **média** da perda de validação.

# %%
HIPER = dict(lote=256, epocas=30, paciencia=5, janela=JANELA, sementes=SEMENTES)
CONFIGS = {
    "base": dict(largura=64, dropout=0.2, taxa=1e-3, decaimento=1e-5),
    "regularizada": dict(largura=32, dropout=0.5, taxa=3e-4, decaimento=1e-4),
}


def prever(modelo, dados, lote=4096):
    modelo.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(modelo(torch.from_numpy(dados[i:i + lote]))).numpy()
                               for i in range(0, len(dados), lote)])


def metricas(p, alvo):
    eps = 1e-7
    return dict(perda=float(-np.mean(alvo * np.log(p + eps) + (1 - alvo) * np.log(1 - p + eps))),
                acuracia=float(np.mean((p > 0.5) == alvo)), brier=float(np.mean((p - alvo) ** 2)))


def treinar(construir, cfg, janela, semente, curvas=False):
    torch.manual_seed(semente)
    np.random.seed(semente)
    modelo = construir(cfg)
    corte = slice(JANELA - janela, JANELA)     # janela menor = últimas fotos da janela completa
    Xtr, Xva = S[idx_treino][:, corte], S[idx_val][:, corte]
    ytr, yva = y[idx_treino], y[idx_val]
    otim = torch.optim.Adam(modelo.parameters(), lr=cfg["taxa"], weight_decay=cfg["decaimento"])
    perda_fn = nn.BCEWithLogitsLoss()
    historico, melhor, melhor_epoca, sem_melhora, melhor_estado = [], np.inf, 0, 0, None
    inicio = time.time()
    for epoca in range(1, HIPER["epocas"] + 1):
        modelo.train()
        ordem = np.random.permutation(len(Xtr))  # embaralha só a ordem dos lotes do treino
        for i in range(0, len(ordem), HIPER["lote"]):
            b = ordem[i:i + HIPER["lote"]]
            otim.zero_grad()
            perda = perda_fn(modelo(torch.from_numpy(Xtr[b])), torch.from_numpy(ytr[b]))
            perda.backward()
            otim.step()
        m_va = metricas(prever(modelo, Xva), yva)
        registro = dict(epoca=epoca, validacao=m_va)
        if curvas:                               # avaliar o treino a cada época custa tempo
            registro["treino"] = metricas(prever(modelo, Xtr), ytr)
        historico.append(registro)
        if m_va["perda"] < melhor - 1e-4:
            melhor, melhor_epoca, sem_melhora = m_va["perda"], epoca, 0
            melhor_estado = {k: v.clone() for k, v in modelo.state_dict().items()}
        else:
            sem_melhora += 1
            if sem_melhora >= HIPER["paciencia"]:
                break
    modelo.load_state_dict(melhor_estado)        # a época informada é a dos pesos restaurados
    segundos = time.time() - inicio
    return dict(semente=semente, melhor_epoca=melhor_epoca, epocas=len(historico),
                segundos=round(segundos, 1), parametros=sum(p.numel() for p in modelo.parameters()),
                treino=metricas(prever(modelo, Xtr), ytr), validacao=metricas(prever(modelo, Xva), yva),
                historico=historico), prever(modelo, S[idx_teste][:, corte]), modelo


resultados, probs_teste = {}, {}


def rodar(nome, construir, cfg, janela):
    resultados[nome], probs_teste[nome] = [], []
    for semente in SEMENTES:
        info, p, modelo = treinar(construir, cfg, janela, semente, curvas=(semente == SEMENTES[0]))
        info.update(config=cfg, janela=janela)
        resultados[nome].append(info)
        probs_teste[nome].append(p)
        if semente == SEMENTES[0]:
            torch.save(modelo.state_dict(), f"{PASTA}/{nome.replace(' ', '_')}_semente{semente}.pt")
    val = [r["validacao"]["perda"] for r in resultados[nome]]
    print(f"{nome:24s} perda val {np.mean(val):.4f} ± {np.std(val, ddof=1):.4f}  "
          f"épocas {[r['melhor_epoca'] for r in resultados[nome]]}  [{time.time() - INICIO:.0f} s]")


escolhida = {}
for arq, construir in ARQUITETURAS.items():
    for nome_cfg, cfg in CONFIGS.items():
        rodar(f"{arq} {nome_cfg}", construir, cfg, JANELA)
    escolhida[arq] = min((k for k in resultados if k.startswith(arq)),
                         key=lambda k: np.mean([r["validacao"]["perda"] for r in resultados[k]]))
    print(f"--> {arq}: configuração escolhida pela validação = {escolhida[arq]}")

# Ablação 1: a GRU escolhida vendo só a foto atual (mede o efeito do histórico)
cfg_gru = resultados[escolhida["GRU"]][0]["config"]
rodar("GRU janela 1", ARQUITETURAS["GRU"], cfg_gru, 1)

# Ablação 2: a CNN escolhida com dilatação 2 (campo receptivo de 7 fotos)
cfg_cnn = resultados[escolhida["CNN 1D"]][0]["config"]
rodar("CNN 1D dilatada", lambda c: CNN1DCausal(F, canais=c["largura"], dropout=c["dropout"], dilatacao=2),
      cfg_cnn, JANELA)

# %% [markdown]
# ## 6. Curvas de convergência (semente 42)

# %%
fig, eixos = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for linha_eixos, arq in zip(eixos, ARQUITETURAS):
    for nome_cfg in CONFIGS:
        info = resultados[f"{arq} {nome_cfg}"][0]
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
    eixo.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
for eixo in eixos[1]:
    eixo.set_xlabel("Época")
fig.tight_layout()
fig.savefig(f"{PASTA}/curvas_convergencia.png", dpi=150)

# %% [markdown]
# ## 7. Referências: Gradient Boosting
# Três versões, todas com os mesmos atributos das redes:
# - **só a foto atual** (comparável à GRU janela 1);
# - **com atributos de momento** (variação em relação à foto anterior do round, como no passo 7),
#   treinado só no treino (mesmos dados das redes);
# - a mesma, treinada em treino+validação, como no passo 7.

# %%
Xdf = pd.DataFrame(X, columns=colunas)
Xgb = criar_atributos_momento(Xdf, pd.Series(round_id)).to_numpy()
gbs = {
    "GB só foto atual": (X, fim_treino),
    "GB com momento": (Xgb, fim_treino),
    "GB com momento (treino+val)": (Xgb, fim_treino_total),
}
for nome, (dados, fim) in gbs.items():
    gb = HistGradientBoostingClassifier(random_state=SEMENTES[0]).fit(dados[:fim], y[:fim])
    resultados[nome] = [dict(treino=metricas(gb.predict_proba(dados[idx_treino])[:, 1], y[idx_treino]),
                             validacao=metricas(gb.predict_proba(dados[idx_val])[:, 1], y[idx_val]))]
    probs_teste[nome] = [gb.predict_proba(dados[idx_teste])[:, 1]]

# %% [markdown]
# ## 8. Teste final
# Cada rede usa os pesos da melhor época na validação. Acurácia: média ± desvio das 5 sementes.

# %%
yte = y[idx_teste]
compra = time_left[idx_teste] > COMPRA
tabela = []
for nome, lista in probs_teste.items():
    accs = [np.mean((p > 0.5) == yte) for p in lista]
    linha = dict(modelo=nome, sementes=len(lista), acuracia=float(np.mean(accs)),
                 acuracia_dp=float(np.std(accs, ddof=1)) if len(lista) > 1 else 0.0,
                 brier=float(np.mean([np.mean((p - yte) ** 2) for p in lista])),
                 log_loss=float(np.mean([metricas(p, yte)["perda"] for p in lista])),
                 auc=float(np.mean([roc_auc_score(yte, p) for p in lista])),
                 compra=float(np.mean([np.mean(((p > 0.5) == yte)[compra]) for p in lista])),
                 andamento=float(np.mean([np.mean(((p > 0.5) == yte)[~compra]) for p in lista])),
                 acc_treino=float(np.mean([r["treino"]["acuracia"] for r in resultados[nome]])),
                 acc_validacao=float(np.mean([r["validacao"]["acuracia"] for r in resultados[nome]])),
                 escolhida=nome in escolhida.values())
    if "melhor_epoca" in resultados[nome][0]:
        linha.update(melhor_epoca=float(np.mean([r["melhor_epoca"] for r in resultados[nome]])),
                     parametros=resultados[nome][0]["parametros"],
                     segundos=float(np.mean([r["segundos"] for r in resultados[nome]])))
    tabela.append(linha)
tabela.append(dict(modelo="Chute da classe majoritária", sementes=1, acuracia=acc_majoritaria,
                   compra=float(np.mean(yte[compra] == majoritaria)),
                   andamento=float(np.mean(yte[~compra] == majoritaria)),
                   brier=float(np.mean((y[idx_treino].mean() - yte) ** 2))))
tabela = pd.DataFrame(tabela)
pd.set_option("display.width", 250)
print(tabela.round(4).to_string(index=False))
tabela.to_csv(f"{PASTA}/tabela_resultados.csv", index=False)
print(f"Fotos do teste no período de compra (time_left > {COMPRA}): {compra.mean():.1%}")

# matriz de confusão das redes escolhidas (semente 42) e do Gradient Boosting
matrizes = {}
for nome in list(escolhida.values()) + ["GB com momento"]:
    m = confusion_matrix(yte, probs_teste[nome][0] > 0.5)
    matrizes[nome] = m.tolist()
    print(f"Matriz de confusão {nome} (linhas: real T/CT; colunas: previsto T/CT): {m.tolist()}")

# %% [markdown]
# ## 9. As diferenças são maiores que o ruído?
# Intervalo de confiança de 95% da diferença de acurácia por bootstrap **agrupado por round**:
# sorteiam-se rounds inteiros com reposição, porque fotos do mesmo round são correlacionadas.
# Para as redes usa-se o acerto médio das 5 sementes em cada foto.

# %%
def acerto_medio(nome):
    return np.mean([(p > 0.5) == yte for p in probs_teste[nome]], axis=0)


def bootstrap_diferenca(a, b, grupos, repeticoes=2000, semente=0):
    rng = np.random.default_rng(semente)
    _, inv = np.unique(grupos, return_inverse=True)
    contagem = np.bincount(inv).astype(float)
    soma_a, soma_b = np.bincount(inv, weights=a), np.bincount(inv, weights=b)
    k = len(contagem)
    difs = np.empty(repeticoes)
    for i in range(repeticoes):
        r = rng.integers(0, k, k)
        difs[i] = (soma_a[r].sum() - soma_b[r].sum()) / contagem[r].sum()
    return float(a.mean() - b.mean()), float(np.percentile(difs, 2.5)), float(np.percentile(difs, 97.5))


comparacoes = [(escolhida["GRU"], "GRU janela 1"), (escolhida["CNN 1D"], escolhida["GRU"]),
               ("CNN 1D dilatada", escolhida["CNN 1D"]), (escolhida["CNN 1D"], "GB com momento"),
               ("GB com momento", "GB só foto atual")]
intervalos = {}
for a, b in comparacoes:
    d, lo, hi = bootstrap_diferenca(acerto_medio(a), acerto_medio(b), round_id[idx_teste])
    intervalos[f"{a} - {b}"] = dict(diferenca=d, ic95=[lo, hi])
    print(f"{a} - {b}: {100 * d:+.2f} pontos  IC 95% [{100 * lo:+.2f}, {100 * hi:+.2f}]")

# %% [markdown]
# ## 10. Acurácia por posição da foto no round e calibração

# %%
pos_te = np.minimum(posicao[idx_teste], 7)
fig, eixo = plt.subplots(figsize=(8, 4.5))
for nome in list(escolhida.values()) + ["GRU janela 1"]:
    a = acerto_medio(nome)
    eixo.plot(range(8), [a[pos_te == k].mean() for k in range(8)], "o-", label=nome)
a = acerto_medio("GB com momento")
eixo.plot(range(8), [a[pos_te == k].mean() for k in range(8)], "s--", label="Gradient Boosting")
rotulos = [f"{k + 1}ª\n(n={np.sum(pos_te == k)})" for k in range(7)] + [f"8ª+\n(n={np.sum(pos_te == 7)})"]
eixo.set_xticks(range(8), rotulos, fontsize=8)
eixo.set_xlabel("Posição da foto no round (na 1ª, a janela só tem a foto atual)")
eixo.set_ylabel("Acurácia no teste (média das sementes)")
eixo.grid(alpha=0.3)
eixo.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{PASTA}/acuracia_por_posicao.png", dpi=150)

fig, eixo = plt.subplots(figsize=(5.5, 5))
faixas = np.linspace(0, 1, 11)
for nome in list(escolhida.values()) + ["GB com momento"]:
    p = probs_teste[nome][0]
    f = np.clip(np.digitize(p, faixas) - 1, 0, 9)
    ok = [k for k in range(10) if np.sum(f == k) >= 50]
    eixo.plot([p[f == k].mean() for k in ok], [yte[f == k].mean() for k in ok], "o-", label=nome)
eixo.plot([0, 1], [0, 1], "k:", label="calibração perfeita")
eixo.set_xlabel("Probabilidade prevista de vitória do CT")
eixo.set_ylabel("Frequência real de vitória do CT")
eixo.set_title("Calibração no teste (semente 42)")
eixo.grid(alpha=0.3)
eixo.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{PASTA}/calibracao.png", dpi=150)

with open(f"{PASTA}/resultados.json", "w", encoding="utf-8") as arq:
    json.dump(dict(hiperparametros=HIPER, configs=CONFIGS, escolhida=escolhida, atributos=F,
                   colunas_constantes_no_treino=constantes, periodo_de_compra=f"time_left > {COMPRA}",
                   divisao={k: len(v) for k, v in divisoes.items()},
                   rounds={k: int(len(np.unique(round_id[v]))) for k, v in divisoes.items()},
                   redes={k: v for k, v in resultados.items()}, teste=tabela.to_dict(orient="records"),
                   matrizes_confusao=matrizes, intervalos=intervalos),
              arq, ensure_ascii=False, indent=1, default=float)
print(f"Resultados salvos em {PASTA}  |  tempo total {time.time() - INICIO:.0f} s")
