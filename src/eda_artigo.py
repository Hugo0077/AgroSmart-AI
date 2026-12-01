"""Figuras e números da análise exploratória usados no artigo (Seção 4.2).

Arquivo NOVO: não altera o src/eda.py. Rode a partir da raiz do repositório:
    python src/eda_artigo.py
Gera artigo/figuras/fig1_distribuicoes.png e artigo/figuras/fig2_correlacao.png
e imprime o resumo dos outliers (critério IQR de 1,5 x IQR).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Crop_recommendation.csv"
OUTPUT = ROOT / "artigo" / "figuras"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
features = df.drop(columns=["label"])

# Resumo dos outliers (IQR) citado no artigo
print("\n=== RESUMO DOS OUTLIERS (IQR) ===")
qualquer = pd.Series(False, index=df.index)
for column in features.columns:
    q1, q3 = df[column].quantile([0.25, 0.75])
    iqr = q3 - q1
    fora = (df[column] < q1 - 1.5 * iqr) | (df[column] > q3 + 1.5 * iqr)
    qualquer |= fora
    print(f"{column}: {fora.mean() * 100:.1f}% | culturas: {df.loc[fora, 'label'].value_counts().to_dict()}")
print(f"Registros com ao menos um outlier: {int(qualquer.sum())} ({qualquer.mean() * 100:.1f}%)")

# Figuras do artigo (tamanho de coluna, rótulos em português e vírgula decimal)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8})
virgula = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
paineis = [("N", "N (nitrogênio)"), ("P", "P (fósforo)"), ("K", "K (potássio)"), ("temperature", "Temperatura (°C)"),
           ("humidity", "Umidade (%)"), ("ph", "pH"), ("rainfall", "Precipitação (mm)")]
nomes = {"N": "N", "P": "P", "K": "K", "temperature": "Temperatura", "humidity": "Umidade", "ph": "pH", "rainfall": "Precipitação"}

fig, axs = plt.subplots(2, 4, figsize=(6.8, 3.7), dpi=300)
pct = {}
for ax, (c, titulo) in zip(axs.flat, paineis):
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    pct[c] = ((df[c] < lo) | (df[c] > hi)).mean() * 100
    ax.hist(df[c], bins=30, color="#9aa5b1", edgecolor="black", linewidth=0.4)
    for limite in (lo, hi):
        if df[c].min() <= limite <= df[c].max():
            ax.axvline(limite, color="#b00020", ls="--", lw=1)
    ax.set_title(titulo, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_formatter(virgula)
    ax.spines[["top", "right"]].set_visible(False)
for ax in axs[:, 0]:
    ax.set_ylabel("Registros", fontsize=8)
ax = axs.flat[7]
ax.axis("off")
linhas = [f"{nomes[c]}: " + f"{pct[c]:.1f}".replace(".", ",") + "%" for c in nomes]
ax.text(0, 1, "Linhas tracejadas:\nlimites do critério IQR\n(1,5 × IQR).\n\nOutliers por atributo:\n" + "\n".join(linhas),
        va="top", fontsize=7.2, linespacing=1.3)
plt.tight_layout()
plt.savefig(OUTPUT / "fig1_distribuicoes.png", facecolor="white")
plt.close()

rotulos = [nomes[c] for c in features.columns]
corr = features.corr().values
fig, ax = plt.subplots(figsize=(3.6, 3.0), dpi=300)
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(7))
ax.set_xticklabels(rotulos, rotation=40, ha="right", fontsize=6.5)
ax.set_yticks(range(7))
ax.set_yticklabels(rotulos, fontsize=6.5)
for i in range(7):
    for j in range(7):
        ax.text(j, i, f"{corr[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=6,
                color="white" if abs(corr[i, j]) > 0.55 else "black")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.ax.tick_params(labelsize=6)
cb.ax.yaxis.set_major_formatter(virgula)
cb.set_label("Correlação de Pearson", fontsize=6.5)
plt.savefig(OUTPUT / "fig2_correlacao.png", facecolor="white", bbox_inches="tight", pad_inches=0.06)
plt.close()

print("\nFiguras salvas em:", OUTPUT)
