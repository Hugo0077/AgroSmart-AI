"""Figuras da Seção 5 do artigo: matriz de confusão (Figura 3) e comparação das
importâncias de atributos (Figura 4).

Arquivo NOVO: não altera nenhum código existente. Requer src/error_analysis.py.
Rode a partir da raiz do repositório:   python src/figuras_resultados.py
Só LÊ o modelo e os dados; salva as figuras em artigo/figuras/.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from error_analysis import importancia_por_permutacao

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artigo" / "figuras"
OUT.mkdir(parents=True, exist_ok=True)

PT = {'apple': 'Maçã', 'banana': 'Banana', 'blackgram': 'Feijão-urd-preto', 'chickpea': 'Grão-de-bico',
      'coconut': 'Coco', 'coffee': 'Café', 'cotton': 'Algodão', 'grapes': 'Uva', 'jute': 'Juta',
      'kidneybeans': 'Feijão-vermelho', 'lentil': 'Lentilha', 'maize': 'Milho', 'mango': 'Manga',
      'mothbeans': 'Feijão-moth', 'mungbean': 'Feijão-mungo', 'muskmelon': 'Melão', 'orange': 'Laranja',
      'papaya': 'Mamão', 'pigeonpeas': 'Feijão-guandu', 'pomegranate': 'Romã', 'rice': 'Arroz',
      'watermelon': 'Melancia'}

df = pd.read_csv(ROOT / "data" / "Crop_recommendation.csv")
X, y = df.drop(columns=["label"]), df["label"]
# Mesma divisão de src/train.py (semente 42, estratificada, 70/15/15).
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=3 / 17, random_state=42, stratify=y_dev)
pipe = joblib.load(ROOT / "models" / "model.joblib")
plt.rcParams.update({"font.family": "DejaVu Serif"})

# Figura 3: matriz de confusão no teste
cls = list(pipe.classes_)
cm = confusion_matrix(y_test, pipe.predict(X_test), labels=cls)
fig, ax = plt.subplots(figsize=(3.9, 3.7), dpi=300)
ax.imshow(cm, cmap="Blues", vmin=0, vmax=15)
lab = [PT[c] for c in cls]
ax.set_xticks(range(22)); ax.set_xticklabels(lab, rotation=90, fontsize=5.5)
ax.set_yticks(range(22)); ax.set_yticklabels(lab, fontsize=5.5)
ax.set_xlabel("Cultura prevista", fontsize=7); ax.set_ylabel("Cultura real", fontsize=7)
for i in range(22):
    for j in range(22):
        if cm[i, j]:
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=5,
                    color="white" if cm[i, j] > 7 else "#b00020", fontweight="bold" if i != j else None)
plt.savefig(OUT / "fig3_matriz_confusao.png", facecolor="white", bbox_inches="tight", pad_inches=0.06)
plt.close()

# Figura 4: importância por impureza x por permutação (validação, 30 repetições)
imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=X.columns)
pm = importancia_por_permutacao(pipe, X_val, y_val).set_index("atributo")
nomes = {"humidity": "Umidade", "N": "Nitrogênio (N)", "rainfall": "Precipitação", "K": "Potássio (K)",
         "P": "Fósforo (P)", "temperature": "Temperatura", "ph": "pH"}
ordem = list(pm.sort_values("media", ascending=False).index)
rot = [nomes[a] for a in ordem]
yy = np.arange(len(ordem))[::-1]
vc = lambda v: f"{v:.3f}".replace(".", ",")
virgula = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))
plt.rcParams.update({"font.size": 9})
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), dpi=300, sharey=True)
axs[0].barh(yy, [imp[a] for a in ordem], color="#9aa5b1", edgecolor="black", hatch="//", linewidth=0.6)
axs[0].set_title("(a) Redução de impureza\n(Random Forest, treino)", fontsize=9)
axs[0].set_xlabel("Importância (soma = 1)")
for yi, a in zip(yy, ordem):
    axs[0].text(imp[a] + 0.004, yi, vc(imp[a]), va="center", fontsize=8)
axs[0].set_xlim(0, 0.31)
axs[1].barh(yy, [pm.loc[a, "media"] for a in ordem], xerr=[pm.loc[a, "desvio"] for a in ordem], color="#3b6ea5",
            edgecolor="black", linewidth=0.6, capsize=2, error_kw={"lw": 0.8})
axs[1].set_title("(b) Permutação\n(validação, queda no F1-macro)", fontsize=9)
axs[1].set_xlabel("Queda média no F1-macro")
for yi, a in zip(yy, ordem):
    axs[1].text(pm.loc[a, "media"] + pm.loc[a, "desvio"] + 0.006, yi, vc(pm.loc[a, "media"]), va="center", fontsize=8)
axs[1].set_xlim(0, 0.37)
axs[0].set_yticks(yy); axs[0].set_yticklabels(rot)
for a in axs:
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="x", alpha=0.25)
    a.xaxis.set_major_formatter(virgula)
plt.tight_layout()
plt.savefig(OUT / "fig4_importancias.png", facecolor="white")
plt.close()
print("Figuras salvas em:", OUT)
