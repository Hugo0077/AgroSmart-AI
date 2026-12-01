"""Verifica o model.joblib no teste e roda a análise de erros do AgroSmart-AI.

Coloque este arquivo e o error_analysis.py na pasta src/ do projeto e rode,
a partir da raiz do repositório:   python src/verificar_modelo.py
Ele só LÊ o modelo e os dados: não treina nem altera o model.joblib.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from error_analysis import analisar_erros, importancia_por_permutacao

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artigo" / "resultados"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "data" / "Crop_recommendation.csv")
X, y = df.drop(columns=["label"]), df["label"]

# Mesma divisão de src/train.py (semente 42, estratificada, 70/15/15).
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=3 / 17, random_state=42, stratify=y_dev)

pipe = joblib.load(ROOT / "models" / "model.joblib")

# 1) O modelo salvo reproduz os números do artigo?
pred = pipe.predict(X_test)
acc = accuracy_score(y_test, pred)
f1 = f1_score(y_test, pred, average="macro")
print("=== 1) VERIFICAÇÃO DO MODELO SALVO ===")
print(f"Amostras de teste: {len(y_test)}  |  erros: {(pred != y_test.values).sum()}")
print(f"Acurácia: {acc:.6f}  (esperado 0.993939)")
print(f"F1-macro: {f1:.6f}  (esperado 0.993933)")
print("CONFERE" if abs(acc - 0.993939) < 1e-6 and abs(f1 - 0.993933) < 1e-6 else "NÃO CONFERE: avise antes de seguir")

rep = classification_report(y_test, pred, zero_division=0, output_dict=True)
print(f"Precisão macro: {rep['macro avg']['precision']:.6f}  |  Revocação macro: {rep['macro avg']['recall']:.6f}")
por_classe = pd.DataFrame(rep).T.iloc[:-3]
print("\nClasses com menor revocação:")
print(por_classe.sort_values("recall").head(5)[["precision", "recall", "f1-score", "support"]].round(3).to_string())

# 2) Análise dos erros
print("\n=== 2) ERROS NO TESTE ===")
erros = analisar_erros(pipe, X_train, y_train, X_test, y_test)
erros.to_csv(OUT / "analise_erros.csv", index=False, encoding="utf-8-sig")
if erros.empty:
    print("Nenhum erro encontrado.")
else:
    print(erros.T.to_string(header=False))

# 3) Importância por permutação (na validação)
print("\n=== 3) IMPORTÂNCIA POR PERMUTAÇÃO (validação, F1-macro) ===")
imp = importancia_por_permutacao(pipe, X_val, y_val)
imp.to_csv(OUT / "importancia_permutacao.csv", index=False, encoding="utf-8-sig")
print(imp.round(6).to_string(index=False))
print("\nArquivos salvos em artigo/: analise_erros.csv e importancia_permutacao.csv")
