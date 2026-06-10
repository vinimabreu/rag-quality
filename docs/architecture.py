"""Render docs/architecture.png. Run: python docs/architecture.py"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

INK = "#312e81"
ACCENT = "#4f46e5"
SOFT = "#eef2ff"
LINE = "#6366f1"
GRAY = "#475569"
GREEN = "#047857"

fig, ax = plt.subplots(figsize=(12, 6.3))
ax.set_xlim(0, 12)
ax.set_ylim(0, 6.3)
ax.axis("off")


def box(x, y, w, h, title, lines, edge=ACCENT, face=SOFT):
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=2, edgecolor=edge, facecolor=face))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=INK)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.62 - i * 0.30, ln, ha="center", va="center",
                fontsize=8.8, color=GRAY)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=LINE, lw=2.2))


ax.text(6, 6.05, "rag-quality", ha="center", fontsize=15, fontweight="bold", color=ACCENT)

# ingest
box(0.3, 3.5, 2.1, 1.3, "Documents", ["chunk", "(overlap)"])
arrow(2.5, 4.15, 3.0, 4.15)

# two retrievers
box(3.0, 4.5, 2.6, 1.1, "Dense", ["model2vec", "cosine"])
box(3.0, 2.8, 2.6, 1.1, "Sparse", ["BM25", "exact terms"])
arrow(5.7, 5.0, 6.3, 4.5)
arrow(5.7, 3.35, 6.3, 3.9)

# fusion
box(6.3, 3.5, 2.1, 1.3, "Fusion", ["RRF", "top-k"])
arrow(8.5, 4.15, 9.0, 4.15)

# abstain gate + answer
box(9.0, 3.5, 2.7, 1.3, "Answer", ["grounded + cited", "abstains if unsure"], edge=GREEN)

# eval harness underneath
box(3.0, 0.7, 5.4, 1.2, "Eval harness", [
    "compare sparse / dense / hybrid on a gold set",
    "hit@k, MRR, recall@k  (measure, do not assume)"], edge=GREEN, face="#ecfdf5")
arrow(4.3, 2.8, 4.3, 1.9)
arrow(7.1, 2.8, 7.1, 1.9)

ax.text(6, 0.25,
        "Core (retrieval + eval + abstention) runs with no API key. Claude generates the final grounded answer.",
        ha="center", fontsize=9.3, color=GRAY)

plt.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "architecture.png")
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print(f"wrote {out}")
