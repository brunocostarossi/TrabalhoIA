import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("csgo_round_snapshots.csv")

y = (df["round_winner"] == "CT").astype(int)
X = df.drop(columns=["round_winner"])

X["bomb_planted"] = X["bomb_planted"].astype(int)

X = pd.get_dummies(X, columns=["map"], dtype=int)

print("Formato final de X:", X.shape)

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.2, shuffle=False
)
print("Treino:", X_treino.shape, "| Teste:", X_teste.shape)
print()

burro = DummyClassifier(strategy="most_frequent").fit(X_treino, y_treino)
print("Acurácia do chute fixo:", round(accuracy_score(y_teste, burro.predict(X_teste)), 4))

logistica = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
logistica.fit(X_treino, y_treino)
previsoes = logistica.predict(X_teste)

print("Acurácia da Regressão Logística:", round(accuracy_score(y_teste, previsoes), 4))
print()
print(classification_report(y_teste, previsoes, target_names=["T", "CT"]))
