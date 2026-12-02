# -*- coding: utf-8 -*-
"""
[0단계] 데이터 분석 그래프

입력: Data/Analysis/  (Data/data_check.py 가 만든 csv)
출력: Data/Analysis/Figure/data_*.png
실행 (Assignment 4 폴더에서): python Data/plot_data_check.py
(그래프 글자는 영어: 이 환경에 한글 폰트가 없음)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ANALYSIS = Path(__file__).resolve().parent / "Analysis"        # Data/Analysis/
DATA = ANALYSIS
FIG = ANALYSIS / "Figure"
FIG.mkdir(exist_ok=True)

NAMES = ["World", "Sports", "Business", "Sci/Tech"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]           # 클래스 색 (모든 그림에서 고정)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#104281"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("saved", FIG / name)


lengths = pd.read_csv(DATA / "lengths.csv")
train = lengths[lengths.split == "train"]

# ----------------------------------------------------------------------
# 1. 길이 분포 (train): 수업 토크나이저 / BERT 토크나이저
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, col, title, marks in [
    (axes[0], "lab_tokens", "Lab tokenizer (regex words) - tokens per article", [64, 128]),
    (axes[1], "bert_tokens", "BERT WordPiece - tokens per article (incl. [CLS], [SEP])", [64, 128]),
]:
    v = train[col]
    ax.hist(v.clip(upper=200), bins=np.arange(0, 202, 4), color=COLORS[0], edgecolor=SURFACE, linewidth=1)
    for L in marks:
        ax.axvline(L, color=INK2, linestyle="--", linewidth=1)
        ax.text(L + 3, ax.get_ylim()[1] * 0.92, f"{L}: {100 * (v > L).mean():.1f}% longer",
                color=INK2, fontsize=9)
    ax.set(title=title, xlabel="tokens (clipped at 200)", ylabel="articles", xlim=(0, 200))
    ax.grid(axis="x", visible=False)
save(fig, "data_length_hist.png")

# ----------------------------------------------------------------------
# 2. 클래스별 길이: 원문 vs 잡음 제거 (수업 토크나이저)
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
pos = np.arange(4)
for offset, col, label, filled in [(-0.18, "lab_tokens", "raw text", True),
                                   (0.18, "lab_tokens_clean", "after noise cleaning", False)]:
    data = [train[train.label == c][col] for c in range(4)]
    bp = ax.boxplot(data, positions=pos + offset, widths=0.3, whis=(1, 99), showfliers=False,
                    patch_artist=True, medianprops=dict(color=INK, linewidth=1.5))
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set(facecolor=color if filled else SURFACE, edgecolor=color, linewidth=2)
    for part in ("whiskers", "caps"):
        for line in bp[part]:
            line.set(color=MUTED, linewidth=1)
ax.set_xticks(pos, NAMES)
ax.set(ylabel="lab tokens per article", title="Length by class (box = 25-75%, whiskers = 1-99%)")
ax.grid(axis="x", visible=False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=MUTED, edgecolor=MUTED),
                   plt.Rectangle((0, 0), 1, 1, facecolor=SURFACE, edgecolor=MUTED, linewidth=2)],
          labels=["raw text (filled)", "after noise cleaning (outline)"], loc="upper left")
save(fig, "data_length_by_class.png")

# ----------------------------------------------------------------------
# 3. 단어 사전 크기 vs <unk> (validation)
# ----------------------------------------------------------------------
cov = pd.read_csv(DATA / "vocab_coverage.csv")
val = cov[cov.split == "validation"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, col, title in [(axes[0], "unk_token_%", "Tokens replaced by <unk> (%)"),
                       (axes[1], "docs_with_unk_%", "Articles with at least one <unk> (%)")]:
    ax.plot(val.vocab_size, val[col], color=COLORS[0], linewidth=2, marker="o", markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=2)
    y20 = val[val.vocab_size == 20_000][col].item()
    ax.annotate(f"lab default 20k: {y20:.1f}%", (20_000, y20), xytext=(12, 12), textcoords="offset points",
                color=INK2, fontsize=9, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(val.vocab_size, [f"{s / 1000:.0f}k" if s % 1000 == 0 else f"all\n{s / 1000:.1f}k" for s in val.vocab_size])
    ax.set(title=title + " - validation", xlabel="vocabulary size (built from train, log scale)", ylim=(0, None))
save(fig, "data_vocab_coverage.png")

# ----------------------------------------------------------------------
# 4. 클래스별 대표 단어 (해당 클래스 비율 >= 90%, 문서 수 상위 10개)
# ----------------------------------------------------------------------
top = pd.read_csv(DATA / "top_words.csv")
fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
for ax, name, color in zip(axes, NAMES, COLORS):
    sub = top[top["class"] == name].head(10)[::-1]
    ax.barh(sub.word, sub.docs_in_class, color=color, edgecolor=SURFACE, linewidth=2, height=0.75)
    ax.set(title=name, xlabel="train articles containing word")
    ax.grid(axis="y", visible=False)
fig.suptitle("Most frequent class-specific words (>= 90% of their articles belong to one class)",
             fontsize=11, color=INK2)
save(fig, "data_top_words.png")

# ----------------------------------------------------------------------
# 5. 괄호 태그(출처)별 클래스 구성 (상위 15개)
# ----------------------------------------------------------------------
tags = pd.read_csv(DATA / "source_tags.csv").head(15)[::-1]
share = tags[NAMES].div(tags.total, axis=0) * 100
fig, ax = plt.subplots(figsize=(10, 5.2))
left = np.zeros(len(tags))
for name, color in zip(NAMES, COLORS):
    ax.barh(tags.tag, share[name], left=left, color=color, edgecolor=SURFACE, linewidth=2, height=0.75, label=name)
    left += share[name].values
for y, n in enumerate(tags.total):
    ax.text(101, y, f"n={n:,}", va="center", fontsize=9, color=INK2)
ax.set(xlim=(0, 112), xlabel="share of articles with this tag (%)")
ax.set_title("Class mix of the 15 most common parenthesised tags (train)", pad=30)
ax.grid(False)
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.0))
save(fig, "data_source_tags.png")

# ----------------------------------------------------------------------
# 6. 클래스끼리 단어 분포 유사도
# ----------------------------------------------------------------------
sim = pd.read_csv(DATA / "class_similarity.csv", index_col=0)
m = sim.values.copy()
np.fill_diagonal(m, np.nan)
fig, ax = plt.subplots(figsize=(5.2, 4.4))
cmap = LinearSegmentedColormap.from_list("blues", BLUES)
cmap.set_bad(GRID)
im = ax.imshow(m, cmap=cmap, vmin=0.35, vmax=0.65)
for i in range(4):
    for j in range(4):
        text = "-" if i == j else f"{m[i, j]:.2f}"
        dark = i != j and m[i, j] > 0.52
        ax.text(j, i, text, ha="center", va="center", fontsize=11, color="#ffffff" if dark else INK)
ax.set_xticks(range(4), NAMES)
ax.set_yticks(range(4), NAMES)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Cosine similarity of class word distributions")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).outline.set_visible(False)
save(fig, "data_class_similarity.png")
