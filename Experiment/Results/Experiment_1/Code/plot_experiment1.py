# -*- coding: utf-8 -*-
"""
[실험 1] 결과 그림

입력: Experiment/Results/Experiment_1/Data/{setting}/   (train_transformer.py → evaluate.save_run 결과)
출력: Experiment/Results/Experiment_1/Figure/{setting}_curve.png      학습 곡선 (loss, accuracy)
      Experiment/Results/Experiment_1/Figure/{setting}_confusion.png  test confusion matrix
Data/ 안에서 history.csv가 있는 설정 폴더를 모두 그린다.

실행 (Assignment 4 폴더에서): python Experiment/Results/Experiment_1/Code/plot_experiment1.py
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

RESULT_DIR = Path(__file__).resolve().parents[1]               # Experiment/Results/Experiment_1/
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


# ----------------------------------------------------------------------
# 설정 비교 (summary.csv). lab_5epoch는 학습 길이가 달라서 비교에서 뺀다.
# ----------------------------------------------------------------------
SEEDS = ["baseline", "baseline_seed1", "baseline_seed2"]           # seed만 다른 baseline = 잡음 폭
GROUPS = [("A. text cleaning", ["clean"]),
          ("B. vocabulary size", ["vocab_10k", "vocab_30k", "vocab_50k"]),
          ("C. pooling", ["pool_max", "pool_cls", "pool_attn"]),
          ("D. combination", ["pool_attn_vocab50k"])]
DIV_NEG, DIV_MID, DIV_POS = "#ec4647", "#efefef", "#257de0"        # diverging: red - gray - blue


def reference(s):
    """비교 기준: seed만 다른 baseline들의 평균 (seed가 1개뿐이면 baseline 그대로).
    seed 42 하나만 기준으로 쓰면 그 seed가 우연히 높거나 낮을 때 모든 수정안의 비교가 함께 치우친다."""
    seeds = [x for x in SEEDS if x in s.index]
    return s.loc[seeds].mean(numeric_only=True), seeds


def plot_comparison(summary):
    """설정별 val / test accuracy. 회색 띠 = seed 3개 baseline의 최소~최대, 실선 = 그 평균(= 비교 기준)"""
    s = summary.set_index("setting")
    order = [x for _, names in GROUPS for x in names if x in s.index]
    if "baseline" not in s.index or not order:
        return
    ref, seeds = reference(s)
    base_name = f"baseline ({len(seeds)}-seed mean)" if len(seeds) > 1 else "baseline"
    rows = [base_name] + order
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(rows) + 1.4), sharey=True)
    for ax, col, title in [(axes[0], "val_acc", "Validation accuracy (%)"),
                           (axes[1], "test_acc", "Test accuracy (%)")]:
        base = ref[col] * 100
        v = pd.concat([pd.Series({base_name: base}), s.loc[order, col] * 100])
        if len(seeds) > 1:                                          # seed별 점 (작은 회색)
            ax.plot(s.loc[seeds, col] * 100, [y[0]] * len(seeds), "|", color=MUTED, markersize=10,
                    markeredgewidth=1.5, label="baseline, each seed")
        if len(seeds) > 1:
            lo, hi = s.loc[seeds, col].min() * 100, s.loc[seeds, col].max() * 100
            ax.axvspan(lo, hi, color=GRID, alpha=0.7, linewidth=0,
                       label=f"baseline seed range (min-max of {len(seeds)} seeds)")
        ax.axvline(base, color=MUTED, linewidth=1)
        ax.hlines(y, base, v, color=AXIS, linewidth=2)
        ax.plot(v, y, "o", color=TRAIN_COLOR, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        for yi, vi in zip(y, v):
            ax.annotate(f"{vi:.2f}", (vi, yi), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK2)
        lo_all = min(v.min(), s.loc[seeds, col].min() * 100)
        pad = max(0.3, (v.max() - lo_all) * 0.25)
        ax.set(title=title, xlim=(lo_all - pad, v.max() + pad))
        ax.grid(axis="y", visible=False)
    if len(seeds) > 1:                                              # 범례는 그림 아래 (점을 가리지 않게)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8.5,
                   bbox_to_anchor=(0.5, -0.04))
    axes[0].set_yticks(y, rows)
    # 그룹 구분선
    pos = 1
    for name, names in GROUPS:
        n = sum(x in s.index for x in names)
        if n:
            for ax in axes:
                ax.axhline(y[pos] + 0.5, color=GRID, linewidth=1)
            axes[0].annotate(name, (1, y[pos] + 0.5), xycoords=("axes fraction", "data"),
                             xytext=(-4, -2), textcoords="offset points", ha="right", va="top",
                             fontsize=8, color=MUTED)
            pos += n
    fig.suptitle("Experiment 1: each modification vs baseline (A-C: one change at a time, D: A-C best two together; seed 42)",
                 fontsize=11, color=INK2)
    save(fig, "comparison_accuracy.png")


def plot_f1_delta(summary):
    """클래스별 test F1 변화량 (설정 - baseline seed 평균, %p). 파랑 = 좋아짐, 빨강 = 나빠짐
    위쪽 seed 줄 = seed만 바꿨을 때 평균에서 벗어나는 정도 (= 잡음 폭)"""
    s = summary.set_index("setting")
    if "baseline" not in s.index:
        return
    ref, seeds = reference(s)
    order = (seeds if len(seeds) > 1 else []) + [x for _, names in GROUPS for x in names if x in s.index]
    if not order:
        return
    cols = [f"test_f1_{n}" for n in ["World", "Sports", "Business", "Sci/Tech"]] + ["test_macro_f1"]
    delta = (s.loc[order, cols] - ref[cols]) * 100
    lim = max(0.5, np.abs(delta.values).max())
    cmap = LinearSegmentedColormap.from_list("div", [DIV_NEG, DIV_MID, DIV_POS])
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(order) + 1.6))
    im = ax.imshow(delta.values, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            ax.text(j, i, f"{delta.values[i, j]:+.2f}", ha="center", va="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(cols)), ["World", "Sports", "Business", "Sci/Tech", "macro"])
    ax.set_yticks(range(len(order)), order)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    n_seed = sum(x in SEEDS for x in order)
    if 0 < n_seed < len(order):                                     # seed 줄(= 잡음 폭)과 수정안 줄 구분
        ax.axhline(n_seed - 0.5, color=INK2, linewidth=1.5)
    ax.set_title(f"Test F1 change vs baseline {len(seeds)}-seed mean (%p)" if len(seeds) > 1
                 else "Test F1 change vs baseline (%p)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_visible(False)
    cbar.set_label("F1 change (%p)", color=INK2)
    save(fig, "comparison_f1_delta.png")


for run in sorted(p for p in DATA.iterdir() if (p / "history.csv").exists()):
    config = json.loads((run / "config.json").read_text())
    plot_curve(run, config)
    plot_confusion(run)

summary = pd.read_csv(DATA / "summary.csv")
plot_comparison(summary)
plot_f1_delta(summary)
