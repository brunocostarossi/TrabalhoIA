"""Gera a apresentação do passo 13 a partir de graficos_aprendizado_profundo/resultados.json.

Rodar depois do notebook/script do passo 13:
    .\\.venv\\Scripts\\python.exe "gerar_apresentacao (rascunho - Claude).py"
"""
import json

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

PASTA = "graficos_aprendizado_profundo (rascunho - Claude)"
SAIDA = "Apresentacao (rascunho - Claude).pptx"
R = json.load(open(f"{PASTA}/resultados.json", encoding="utf-8"))
TESTE = {linha["modelo"]: linha for linha in R["teste"]}
ESC = R["escolhida"]

ESCURO = RGBColor(0x1B, 0x1F, 0x27)
CLARO = RGBColor(0xFF, 0xFF, 0xFF)
TEXTO = RGBColor(0x22, 0x26, 0x30)
SUAVE = RGBColor(0x6B, 0x72, 0x80)
CT = RGBColor(0x3A, 0x7B, 0xD5)      # azul dos contra-terroristas
T = RGBColor(0xE0, 0x9B, 0x2D)       # laranja dos terroristas
CARTAO = RGBColor(0xF1, 0xF3, 0xF6)
FONTE_T, FONTE_C = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
VAZIO = prs.slide_layouts[6]


def pct(x):
    return f"{100 * x:.1f}%".replace(".", ",")


def texto(slide, x, y, w, h, conteudo, tam=16, cor=TEXTO, negrito=False, fonte=FONTE_C,
          alinhar=PP_ALIGN.LEFT, ancora=MSO_ANCHOR.TOP):
    caixa = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = caixa.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = ancora
    tf.margin_left = tf.margin_right = 0
    linhas = conteudo if isinstance(conteudo, list) else [conteudo]
    for i, linha in enumerate(linhas):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = alinhar
        p.space_after = Pt(8)
        run = p.add_run()
        run.text = linha
        run.font.size, run.font.color.rgb, run.font.bold, run.font.name = Pt(tam), cor, negrito, fonte
    return caixa


def marcadores(slide, x, y, w, h, itens, tam=17):
    caixa = texto(slide, x, y, w, h, [f"•  {i}" for i in itens], tam=tam)
    for p in caixa.text_frame.paragraphs:
        p.space_after = Pt(12)
    return caixa


def fundo(slide, cor):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = cor


def novo(titulo, notas, escuro=False):
    s = prs.slides.add_slide(VAZIO)
    fundo(s, ESCURO if escuro else CLARO)
    if titulo:
        texto(s, 0.7, 0.45, 12, 0.9, titulo, tam=34, negrito=True, fonte=FONTE_T,
              cor=CLARO if escuro else TEXTO)
    s.notes_slide.notes_text_frame.text = notas
    return s


def cartao(slide, x, y, w, h, numero, rotulo, cor):
    forma = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    forma.fill.solid()
    forma.fill.fore_color.rgb = CARTAO
    forma.line.fill.background()
    forma.adjustments[0] = 0.08
    texto(slide, x + 0.25, y + 0.2, w - 0.5, 0.9, numero, tam=40, negrito=True, cor=cor, fonte=FONTE_T)
    texto(slide, x + 0.25, y + 1.15, w - 0.5, h - 1.3, rotulo, tam=14, cor=SUAVE)


def caixa_bloco(slide, x, y, w, h, rotulo, cor, tam=14):
    forma = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    forma.fill.solid()
    forma.fill.fore_color.rgb = cor
    forma.line.fill.background()
    tf = forma.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = rotulo
    run.font.size, run.font.color.rgb, run.font.bold, run.font.name = Pt(tam), CLARO, True, FONTE_C


def seta(slide, x, y, w=0.45):
    forma = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(0.35))
    forma.fill.solid()
    forma.fill.fore_color.rgb = SUAVE
    forma.line.fill.background()


def tabela(slide, x, y, w, linhas, larguras, tam=14, destaque=None):
    t = slide.shapes.add_table(len(linhas), len(linhas[0]), Inches(x), Inches(y), Inches(w),
                               Inches(0.45 * len(linhas))).table
    for j, lw in enumerate(larguras):
        t.columns[j].width = Inches(lw)
    for i, linha in enumerate(linhas):
        for j, valor in enumerate(linha):
            c = t.cell(i, j)
            c.text = str(valor).replace(".", ",") if isinstance(valor, float) else str(valor)
            c.fill.solid()
            c.fill.fore_color.rgb = ESCURO if i == 0 else (RGBColor(0xFD, 0xF1, 0xDC) if destaque == i else
                                                           (CARTAO if i % 2 else CLARO))
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                for run in p.runs:
                    run.font.size, run.font.name = Pt(tam), FONTE_C
                    run.font.bold = i == 0 or destaque == i
                    run.font.color.rgb = CLARO if i == 0 else TEXTO
    return t


# 1. Capa
s = novo(None, "Apresentar o tema e a pergunta: o histórico do round ajuda a prever o vencedor?", escuro=True)
texto(s, 0.9, 2.0, 11.5, 1.6, "Quem vence o round?", tam=54, negrito=True, cor=CLARO, fonte=FONTE_T)
texto(s, 0.9, 3.35, 11.5, 1.0, "CNN 1D x GRU para prever o vencedor de rounds de CS:GO", tam=26, cor=T)
texto(s, 0.9, 5.3, 11.5, 1.2, ["Introdução ao Aprendizado Profundo – Segundo Trabalho – 2026-2",
                               "Equipe: Bruno Costa Rossi"], tam=16, cor=RGBColor(0xC9, 0xCD, 0xD4))

# 2. Problema e aplicações
s = novo("O problema",
         "Classificação binária: dado o estado do round num instante, qual time vence? "
         "Cada round vira uma série temporal de fotos, por isso o tema 3 (séries temporais).")
texto(s, 0.7, 1.55, 6.0, 2.2, ["Dado o estado de um round num instante, prever quem vence: "
                               "Contra-Terroristas (CT) ou Terroristas (T), com uma probabilidade.",
                               "Cada round é uma sequência de fotos a cada ~20 s: uma série temporal."], tam=18)
texto(s, 7.3, 1.55, 5.3, 0.5, "Aplicações", tam=20, negrito=True, fonte=FONTE_T)
marcadores(s, 7.3, 2.1, 5.3, 4.5, ["Probabilidade de vitória ao vivo em transmissões",
                                   "Análise tática: quanto cada ação mudou as chances",
                                   "Avaliação de jogadores (Xenopoulos et al., 2020)",
                                   "Detecção de momentos decisivos para destaques"])
caixa_bloco(s, 0.7, 4.4, 1.7, 0.9, "foto t−2", CT)
seta(s, 2.5, 4.68)
caixa_bloco(s, 3.05, 4.4, 1.7, 0.9, "foto t−1", CT)
seta(s, 4.85, 4.68)
caixa_bloco(s, 5.4, 4.4, 1.3, 0.9, "foto t", T)
texto(s, 0.7, 5.5, 6.0, 0.8, "→ P(CT vence | fotos até t)", tam=18, negrito=True, cor=TEXTO)

# 3. Dados
d = R["divisao"]
s = novo("Os dados",
         "Base do Kaggle. Corrigimos o rótulo da 1ª foto do período de compra, que pertence ao round "
         "anterior. Divisão em ordem para não vazar fotos do mesmo round entre treino e teste.")
cartao(s, 0.7, 1.7, 3.8, 2.0, "106.856", "fotos depois da correção de rótulos", CT)
cartao(s, 4.75, 1.7, 3.8, 2.0, "15.554", "rounds", T)
cartao(s, 8.8, 1.7, 3.8, 2.0, str(R["atributos"] - 1), "atributos por foto: vida, colete, armas, bomba, tempo...", CT)
marcadores(s, 0.7, 4.2, 12, 3.0, [
    "Base: CS:GO Round Winner Classification (Kaggle), uma foto a cada ~20 s de cada round",
    "Divisão em ordem, sem embaralhar: " + f"treino {d['treino']:,} · validação {d['validacao']:,} · "
    f"teste {d['teste']:,} fotos".replace(",", "."),
    "Rótulo corrigido: a 1ª foto do período de compra trazia o vencedor do round anterior"])

# 4. Entrada
s = novo("Representação da entrada",
         "Para cada foto t, a rede vê as 8 fotos mais recentes do mesmo round. Rounds curtos são "
         "completados com zeros e um canal de máscara diz quais posições são reais.")
for k in range(8):
    real = k >= 4
    caixa_bloco(s, 0.7 + k * 1.05, 1.9, 0.9, 2.4, f"t−{7 - k}" if k < 7 else "t", CT if real else SUAVE, tam=13)
texto(s, 0.7, 4.45, 8.4, 0.8, "Exemplo: 4ª foto do round → 4 posições reais (azul) e 4 de preenchimento (cinza)",
      tam=14, cor=SUAVE)
marcadores(s, 9.4, 1.85, 3.4, 4.5, ["Tensor (lote, 8, 112)", "111 atributos padronizados + 1 máscara",
                                    "Saída: 1 logit → sigmoide = P(CT vence)"], tam=16)
texto(s, 0.7, 5.4, 12, 1.2, "Só o passado do próprio round entra na janela: nada do futuro, nada de outros rounds.",
      tam=18, negrito=True)

# 5. Arquiteturas
s = novo("Arquiteturas comparadas",
         "CNN 1D causal: filtros deslizam no tempo e só olham o passado; campo receptivo de 5 fotos. "
         "GRU: lê as fotos em ordem e guarda um estado oculto com portas de reinício e atualização.")
texto(s, 0.7, 1.5, 5.8, 0.5, "CNN 1D causal", tam=22, negrito=True, cor=CT, fonte=FONTE_T)
for i, rot in enumerate(["Conv1d núcleo 3 (pad à esquerda) + ReLU", "Conv1d núcleo 3 + ReLU",
                         "Saída no último instante", "Linear → 1 logit"]):
    caixa_bloco(s, 0.7, 2.15 + i * 1.05, 5.6, 0.8, rot, CT, tam=15)
texto(s, 7.0, 1.5, 5.8, 0.5, "GRU", tam=22, negrito=True, cor=T, fonte=FONTE_T)
for i, rot in enumerate(["GRU: 1 camada, lê t−7 … t", "Portas de reinício e atualização",
                         "Estado oculto final", "Linear → 1 logit"]):
    caixa_bloco(s, 7.0, 2.15 + i * 1.05, 5.6, 0.8, rot, T, tam=15)
texto(s, 0.7, 6.45, 12, 0.6, "Ablação: a mesma GRU vendo só a foto atual (janela 1) mede quanto o histórico ajuda.",
      tam=15, cor=SUAVE)

# 6. Implementação
cb, cr = R["configs"]["base"], R["configs"]["regularizada"]
s = novo("Implementação e hiperparâmetros",
         "Perda: entropia cruzada binária com logits. Otimizador Adam. Parada antecipada pela perda de "
         "validação, com restauração dos melhores pesos. A configuração é escolhida só pela validação.")
tabela(s, 0.7, 1.6, 7.4, [
    ["Hiperparâmetro", "base", "regularizada"],
    ["Filtros / unidades", cb["largura"], cr["largura"]],
    ["Dropout", cb["dropout"], cr["dropout"]],
    ["Taxa de aprendizado (Adam)", cb["taxa"], cr["taxa"]],
    ["Decaimento de pesos", cb["decaimento"], cr["decaimento"]],
    ["Lote / máx. épocas / paciência", "256 / 30 / 5", "256 / 30 / 5"],
], [3.6, 1.9, 1.9], tam=15)
marcadores(s, 8.6, 1.6, 4.2, 5.0, ["Perda: BCEWithLogitsLoss", "Otimizador: Adam",
                                   "Parada antecipada pela validação", "PyTorch, CPU",
                                   f"Escolhidas: {ESC['CNN 1D']} e {ESC['GRU']}"], tam=16)

# 7. Convergência
s = novo("Convergência",
         "Tracejado = treino, contínuo = validação; o ponto marca a época escolhida. A perda de treino "
         "cai sempre, a de validação para de cair cedo: sinal de sobreajuste, controlado pela parada antecipada.")
s.shapes.add_picture(f"{PASTA}/curvas_convergencia.png", Inches(0.7), Inches(1.45), width=Inches(8.3))
marcadores(s, 9.3, 1.6, 3.6, 5.0, ["Treino segue melhorando", "Validação estabiliza cedo",
                                   "Parada antecipada guarda a melhor época",
                                   "Configuração regularizada atrasa o sobreajuste"], tam=15)

# 8. Resultados
linhas = [["Modelo", "Treino", "Validação", "Teste", "Compra", "Andamento", "Brier"]]
ordem = [ESC["CNN 1D"], ESC["GRU"], "GRU janela 1", "Gradient Boosting (passo 7)"]
for nome in ordem:
    t = TESTE[nome]
    linhas.append([nome, pct(t["acc_treino"]) if t.get("acc_treino") == t.get("acc_treino") and t.get("acc_treino") is not None else "—",
                   pct(t["acc_validacao"]) if t.get("acc_validacao") is not None and t.get("acc_validacao") == t.get("acc_validacao") else "—",
                   pct(t["acuracia"]), pct(t["compra"]), pct(t["andamento"]), f"{t['brier']:.3f}".replace(".", ",")])
s = novo("Resultados no teste",
         "Teste usado uma vez, com os pesos escolhidos pela validação. Compra = antes do round começar.")
tabela(s, 0.7, 1.6, 11.9, linhas, [4.1, 1.3, 1.4, 1.3, 1.2, 1.4, 1.2], tam=15)
melhor_rede = max(ordem[:3], key=lambda n: TESTE[n]["acuracia"])
cartao(s, 0.7, 4.3, 3.8, 2.4, pct(TESTE[melhor_rede]["acuracia"]), f"melhor rede no teste ({melhor_rede})", CT)
cartao(s, 4.75, 4.3, 3.8, 2.4, pct(TESTE["Gradient Boosting (passo 7)"]["acuracia"]), "Gradient Boosting (referência)", T)
cartao(s, 8.8, 4.3, 3.8, 2.4, "50%", "chute fixo", SUAVE)

# 9. Por posição
s = novo("O histórico ajuda?",
         "Acurácia por posição da foto dentro do round. Se o histórico ajudasse, a GRU de janela 8 se "
         "afastaria da GRU de janela 1 nas posições mais avançadas.")
s.shapes.add_picture(f"{PASTA}/acuracia_por_posicao.png", Inches(0.7), Inches(1.7), width=Inches(8.0))
g8, g1 = TESTE[ESC["GRU"]]["acuracia"], TESTE["GRU janela 1"]["acuracia"]
marcadores(s, 9.0, 1.6, 3.9, 5.0, [f"GRU janela 8: {pct(g8)}", f"GRU janela 1: {pct(g1)}",
                                   f"Diferença: {100 * (g8 - g1):+.1f}".replace(".", ",") + " ponto",
                                   "Ganho pequeno, perto da variação entre execuções",
                                   "Acurácia sobe até a 6ª foto e cai em rounds longos"], tam=16)

# 10. Conclusões
s = novo("Conclusões",
         "Mensagem final: as redes chegam perto do Gradient Boosting, mas o histórico pouco acrescenta, "
         "porque a foto atual já resume quase tudo (jogadores vivos, vida, bomba).", escuro=True)
marcadores(s, 0.7, 1.6, 12, 4.5, [
    f"CNN 1D ({pct(TESTE[ESC['CNN 1D']]['acuracia'])}) e GRU ({pct(TESTE[ESC['GRU']]['acuracia'])}) "
    f"ficam próximas do Gradient Boosting ({pct(TESTE['Gradient Boosting (passo 7)']['acuracia'])})",
    "O histórico do round acrescenta pouco: a foto atual já resume o estado",
    "Redes sobreajustam rápido; dropout, decaimento e parada antecipada são essenciais",
    "Em dados tabulares, árvores seguem fortes (Grinsztajn et al., 2022)",
    "Próximos passos: posição dos jogadores (demos) e modelos em grafo"], tam=20)
for p in s.shapes[-1].text_frame.paragraphs:
    for r in p.runs:
        r.font.color.rgb = CLARO

# 11. Referências
s = novo("Principais referências",
         "Lista completa no relatório, incluindo bibliotecas e uso de IA (Claude, Anthropic).")
texto(s, 0.7, 1.5, 12, 5.6, [
    "Cho et al. Learning Phrase Representations using RNN Encoder–Decoder… EMNLP 2014 (GRU)",
    "Bai, Kolter, Koltun. An Empirical Evaluation of Generic Convolutional and Recurrent Networks… arXiv:1803.01271",
    "Hewamalage, Bergmeir, Bandara. RNNs for Time Series Forecasting. Int. J. Forecasting 37(1), 2021",
    "Kingma, Ba. Adam: A Method for Stochastic Optimization. ICLR 2015",
    "Srivastava et al. Dropout. JMLR 15, 2014",
    "Grinsztajn, Oyallon, Varoquaux. Why do tree-based models still outperform deep learning…? NeurIPS 2022",
    "Xenopoulos, Doraiswamy, Silva. Valuing Player Actions in CS:GO. IEEE Big Data 2020",
    "Dados: CS:GO Round Winner Classification (Kaggle) · Código: PyTorch, scikit-learn · IA: Claude (Anthropic)",
], tam=14)

prs.save(SAIDA)
print("Salvo:", SAIDA, "com", len(prs.slides), "slides")
