# -*- coding: utf-8 -*-
"""
[실험 3] 결과 그림 (plot_experiment1.py와 같은 코드 + 설정별 비교 그림)

입력: Experiment/Results/Experiment_3/Data/{setting}/   (Colab bert_finetune.ipynb 결과 zip을 Experiment/Results/ 에 푼 것)
출력: Experiment/Results/Experiment_3/Figure/{setting}_curve.png      학습 곡선 (loss, accuracy)
      Experiment/Results/Experiment_3/Figure/{setting}_confusion.png  test confusion matrix
Data/ 안에서 history.csv가 있는 설정 폴더를 모두 그린다.

실행 (Assignment 4 폴더에서): python Experiment/Results/Experiment_3/Code/plot_experiment3.py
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

RESULT_DIR = Path(__file__).resolve().parents[1]               # Experiment/Results/Experiment_3/
DATA = RESULT_DIR / "Data"
FIG = RESULT_DIR / "Figure"
FIG.mkdir(exist_ok=True)

TRAIN_COLOR, VAL_COLOR = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUES = ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#104281"]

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


def plot_curve(run, config):
    """학습 곡선: epoch별 train / validation loss, accuracy. 점선 = 가중치를 되돌린 epoch"""
    hist = pd.read_csv(run / "history.csv")
    best = config.get("best_epoch")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, metric, title, scale in [(axes[0], "loss", "Cross-entropy loss", 1),
                                     (axes[1], "acc", "Accuracy (%)", 100)]:
        for split, color, label in [("train", TRAIN_COLOR, "Train"), ("val", VAL_COLOR, "Validation")]:
            y = hist[f"{split}_{metric}"] * scale
            ax.plot(hist.epoch, y, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=label)
            ax.annotate(f"{y.iloc[-1]:.3f}" if scale == 1 else f"{y.iloc[-1]:.1f}",
                        (hist.epoch.iloc[-1], y.iloc[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK2)
        if best:
            ax.axvline(best, color=MUTED, linestyle="--", linewidth=1)
        ax.set_xticks(hist.epoch)
        ax.set(title=title, xlabel="epoch", xlim=(hist.epoch.min() - 0.3, hist.epoch.max() + 0.6))
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper center")
    if best:
        axes[0].text(best, axes[0].get_ylim()[1], f" restored (epoch {best})", va="top",
                     fontsize=9, color=MUTED)
    fig.suptitle(f"{run.name}: learning curve", fontsize=11, color=INK2)
    save(fig, f"{run.name}_curve.png")


def plot_confusion(run):
    """test confusion matrix: 칸 = 개수 + 행 비율(= 그 클래스의 recall), 색 = 행 비율"""
    cm = pd.read_csv(run / "confusion_test.csv", index_col=0)
    acc = pd.read_csv(run / "metrics_test.csv", index_col=0).loc["accuracy", "f1"]
    rate = cm.values / cm.values.sum(axis=1, keepdims=True) * 100
    names = list(cm.columns)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(rate, cmap=LinearSegmentedColormap.from_list("blues", BLUES), vmin=0, vmax=100)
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
    ax.set_title(f"{run.name}: test confusion matrix (acc {acc * 100:.2f}%)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_visible(False)
    cbar.set_label("% of true class", color=INK2)
    save(fig, f"{run.name}_confusion.png")


for run in sorted(p for p in DATA.iterdir() if (p / "history.csv").exists()):
    config = json.loads((run / "config.json").read_text())
    plot_curve(run, config)
    plot_confusion(run)
