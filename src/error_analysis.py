"""Análise de erros do AgroSmart-AI (modelo de apoio ao artigo).

Uso: importe a MESMA divisão treino/validação/teste de src/train.py
(mesma semente e mesma estratificação) e chame analisar_erros().
O teste só é usado para diagnóstico: não deve orientar novos ajustes.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def analisar_erros(pipe, X_train, y_train, X_test, y_test, top_k=3):
    """Lista os erros do teste com probabilidades e desvios (z-score)
    dos atributos em relação à classe real e à classe prevista."""
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)
    classes = np.array(pipe.classes_)
    y_test = pd.Series(y_test).reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    erros = np.where(pred != y_test.values)[0]

    medias = X_train.groupby(np.asarray(y_train)).mean()
    desvios = X_train.groupby(np.asarray(y_train)).std()

    linhas = []
    for i in erros:
        ordem = np.argsort(proba[i])[::-1][:top_k]
        linha = {
            "indice_teste": int(i),
            "classe_real": y_test[i],
            "classe_prevista": pred[i],
            "prob_prevista": round(float(proba[i].max()), 3),
            "prob_classe_real": round(float(proba[i][list(classes).index(y_test[i])]), 3),
            "top_k": ", ".join(f"{classes[j]} ({proba[i][j]:.2f})" for j in ordem),
        }
        for col in X_test.columns:
            for rotulo, cls in (("real", y_test[i]), ("prev", pred[i])):
                z = (X_test.loc[i, col] - medias.loc[cls, col]) / desvios.loc[cls, col]
                linha[f"z_{col}_vs_{rotulo}"] = round(float(z), 2)
        linhas.append(linha)
    return pd.DataFrame(linhas)


def importancia_por_permutacao(pipe, X_val, y_val, seed=42):
    """Importância por permutação na VALIDAÇÃO (não no teste)."""
    r = permutation_importance(pipe, X_val, y_val, scoring="f1_macro",
                               n_repeats=30, random_state=seed)
    return (pd.DataFrame({"atributo": X_val.columns,
                          "media": r.importances_mean,
                          "desvio": r.importances_std})
            .sort_values("media", ascending=False))


if __name__ == "__main__":
    # Exemplo: troque pelo carregamento real (modelo e divisão de train.py)
    pipe = joblib.load("models/model.joblib")
    raise SystemExit("Importe X_train, y_train, X_val, y_val, X_test, y_test de src/train.py")
