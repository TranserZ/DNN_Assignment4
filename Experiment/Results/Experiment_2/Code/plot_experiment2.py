# -*- coding: utf-8 -*-
"""
[실험 2] 결과 그림

입력: Experiment/Results/Experiment_2/Data/   (Experiment/Code/Experiment_2/zero_shot.py 결과)
출력: Experiment/Results/Experiment_2/Figure/
      exp2_steps.png       방법 개발 단계별 validation / test 정확도
      exp2_grid.png        패턴 x (verbalizer, 보정) 조합별 validation 정확도 (원문 기준)
      exp2_confusion.png   최종 방법의 test confusion matrix
실행 (Assignment 4 폴더에서): python Experiment/Results/Experiment_2/Code/plot_experiment2.py
(그래프 글자는 영어: 이 환경에 한글 폰트가 없음)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

RESULT_DIR = Path(__file__).resolve().parents[1]               # Experiment/Results/Experiment_2/
DATA = RESULT_DIR / "Data"
FIG = RESULT_DIR / "Figure"
FIG.mkdir(exist_ok=True)

VAL_COLOR, TEST_COLOR = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUES = ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#104281"]
CMAP = LinearSegmentedColormap.from_list("blues", BLUES)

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


summary = pd.read_csv(DATA / "summary.csv")
summary = summary[summary.setting.str.startswith("step")].reset_index(drop=True)
configs = {s: json.loads((DATA / s / "config.json").read_text()) for s in summary.setting}

# ----------------------------------------------------------------------
# 1. 단계별 정확도
# ----------------------------------------------------------------------
def step_label(setting):
    c = configs[setting]
    num, what = setting.replace("step", "").split("_", 1)
    choice = {"pattern": "+".join(c["patterns"]), "verbalizer": c["verbalizer"], "calibration": c["calibration"],
              "text": c["text"], "ensemble": f"{len(c['patterns'])} pattern(s)"}[what]
    return f"{num}. {what}\n({choice})"

x = np.arange(len(summary))
fig, ax = plt.subplots(figsize=(max(7, 1.9 * len(x)), 4.2))
for offset, col, color, label in [(-0.18, "val_acc", VAL_COLOR, f"Validation ({configs[summary.setting[0]]['val_size']:,})"),
                                  (0.18, "test_acc", TEST_COLOR, f"Test ({configs[summary.setting[0]]['test_size']:,})")]:
    vals = summary[col] * 100
    ax.bar(x + offset, vals, width=0.34, color=color, edgecolor=SURFACE, linewidth=2, label=label)
    for xi, v in zip(x + offset, vals):
        ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
ax.axhline(25, color=MUTED, linestyle="--", linewidth=1, label="chance (25%)")
ax.set_xticks(x, [step_label(s) for s in summary.setting])
ax.set(ylabel="accuracy (%)", ylim=(0, 108), yticks=range(0, 101, 20),
       title="BERT-large without training: method development (chosen on validation)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left")
save(fig, "exp2_steps.png")

# ----------------------------------------------------------------------
# 2. 조합별 validation 정확도 (원문)
# ----------------------------------------------------------------------
grid = pd.read_csv(DATA / "dev_grid_val.csv")
text = "raw" if "raw" in set(grid.text) else grid.text.iloc[0]
g = grid[grid.text == text].copy()
g["combo"] = g.verbalizer + "\n" + g.calibration.str.replace("_", " ")
table = g.pivot(index="pattern", columns="combo", values="val_acc") * 100
order = [f"{v}\n{c.replace('_', ' ')}" for v in ["pet", "multi4", "all8"] for c in ["none", "content_free", "val_prior"]]
table = table[[c for c in order if c in table.columns]]
fig, ax = plt.subplots(figsize=(1.05 * table.shape[1] + 2, 0.55 * table.shape[0] + 1.8))
im = ax.imshow(table.values, cmap=CMAP, vmin=25, vmax=max(90, np.nanmax(table.values)), aspect="auto")
for i in range(table.shape[0]):
    for j in range(table.shape[1]):
        v = table.values[i, j]
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9, color="#ffffff" if v > 65 else INK)
ax.set_xticks(range(table.shape[1]), table.columns, fontsize=8.5)
ax.set_yticks(range(table.shape[0]), table.index)
ax.set(xlabel="verbalizer / calibration", ylabel="pattern")
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title(f"Validation accuracy (%) of single-pattern combinations ({text} text)")
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).outline.set_visible(False)
save(fig, "exp2_grid.png")

# ----------------------------------------------------------------------
# 3. 최종 방법의 test confusion matrix
# ----------------------------------------------------------------------
final = summary.setting.iloc[-1]
cm = pd.read_csv(DATA / final / "confusion_test.csv", index_col=0)
acc = pd.read_csv(DATA / final / "metrics_test.csv", index_col=0).loc["accuracy", "f1"]
rate = cm.values / cm.values.sum(axis=1, keepdims=True) * 100
names = list(cm.columns)
fig, ax = plt.subplots(figsize=(5.6, 4.6))
im = ax.imshow(rate, cmap=CMAP, vmin=0, vmax=100)
for i in range(len(names)):
    for j in range(len(names)):
        ax.text(j, i, f"{cm.values[i, j]:,}\n{rate[i, j]:.1f}%", ha="center", va="center", fontsize=9,
                color="#ffffff" if rate[i, j] > 55 else INK)
ax.set_xticks(range(len(names)), names)
ax.set_yticks(range(len(names)), names)
ax.set(xlabel="predicted", ylabel="true")
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title(f"{final}: test confusion matrix (acc {acc * 100:.2f}%)")
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.outline.set_visible(False)
cbar.set_label("% of true class", color=INK2)
save(fig, "exp2_confusion.png")
