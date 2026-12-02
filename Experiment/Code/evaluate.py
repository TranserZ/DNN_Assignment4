# -*- coding: utf-8 -*-
"""
[1단계] 공통 채점 + 결과 저장 함수 (실험 1~3이 모두 사용)

evaluate(y_true, y_pred)
    클래스별 precision / recall / F1, accuracy, macro·weighted 평균, confusion matrix를 계산하고 출력한다.

save_run(exp, setting, config, val_true, val_pred, test_true, test_pred, history)
    실험 설정 1개의 결과를 저장한다.
    Experiment/Results/Experiment_{exp}/Data/
    ├── summary.csv            모든 설정을 한 줄씩 모은 비교표 (같은 setting 이름으로 다시 저장하면 그 줄을 교체)
    └── {setting}/
        ├── config.json        하이퍼파라미터
        ├── history.csv        epoch별 train/val loss, acc (history를 넘긴 경우만)
        ├── metrics_val.csv    클래스별 P/R/F1 + 평균 + accuracy (accuracy는 sklearn 표처럼 f1 칸에 기록)
        ├── metrics_test.csv   (test를 넘긴 경우만)
        ├── confusion_val.csv  4x4 confusion matrix (행 = 정답, 열 = 예측)
        └── confusion_test.csv (test를 넘긴 경우만)
    그림은 각 실험의 Experiment/Results/Experiment_N/Code/ 스크립트가 이 csv로 그린다.

실험 코드에서 사용 (Experiment/Code/Experiment_N/*.py):
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))   # Experiment/Code
    from evaluate import evaluate, save_run

검증: python Experiment/Code/evaluate.py   (가짜 예시로 확인, 프로젝트에 파일을 만들지 않음)
"""

import json
from pathlib import Path

try:
    import fcntl                                                     # 파일 잠금 (Windows에는 없음)
except ImportError:
    fcntl = None

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

NAMES = ["World", "Sports", "Business", "Sci/Tech"]                 # 라벨 0, 1, 2, 3
RESULTS = Path(__file__).resolve().parents[1] / "Results"          # Experiment/Results


def evaluate(y_true, y_pred, title=None, verbose=True):
    """정답과 예측(정수 라벨 0~3)으로 점수를 계산한다."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(len(NAMES)))
    n = len(y_true)

    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    acc = float((y_true == y_pred).mean())
    w = support / n                                                  # weighted 평균용: 클래스별 비율

    table = pd.DataFrame({"precision": p, "recall": r, "f1": f1, "support": support}, index=NAMES)
    table.loc["macro avg"] = [p.mean(), r.mean(), f1.mean(), n]      # 4개 클래스 단순 평균
    table.loc["weighted avg"] = [(p * w).sum(), (r * w).sum(), (f1 * w).sum(), n]
    table.loc["accuracy"] = [np.nan, np.nan, acc, n]
    table["support"] = table["support"].astype(int)

    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=NAMES, columns=NAMES)
    cm.index.name = "true \\ pred"

    if verbose:
        if title:
            print(f"\n=== {title} ===")
        print(table.round(4).to_string(na_rep=""))
        print("\nconfusion matrix (행 = 정답, 열 = 예측)")
        print(cm.to_string())

    return {"accuracy": acc, "macro_f1": float(f1.mean()), "table": table, "confusion": cm}


def save_run(exp, setting, config, val_true, val_pred, test_true=None, test_pred=None,
             history=None, root=RESULTS, verbose=True):
    """실험 설정 1개의 결과를 Results/Experiment_{exp}/Data/{setting}/ 에 저장하고 summary.csv를 갱신한다.

    config : 하이퍼파라미터 dict
    history: 수업 코드 형식 dict {"train_loss": [...], "val_loss": [...], "train_acc": [...], "val_acc": [...]}
    """
    data_dir = root / f"Experiment_{exp}" / "Data"
    out = data_dir / setting
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "config.json", "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False, default=str)

    if history is not None:
        hist = pd.DataFrame(history)
        hist.index = range(1, len(hist) + 1)                          # epoch 1부터
        hist.to_csv(out / "history.csv", index_label="epoch")

    splits = [("val", val_true, val_pred)]
    if test_pred is not None:
        splits.append(("test", test_true, test_pred))

    row = {"setting": setting}
    for split, y_true, y_pred in splits:
        res = evaluate(y_true, y_pred, title=f"Experiment {exp} / {setting} / {split}", verbose=verbose)
        res["table"].to_csv(out / f"metrics_{split}.csv")
        res["confusion"].to_csv(out / f"confusion_{split}.csv")
        row[f"{split}_acc"] = res["accuracy"]
        row[f"{split}_macro_f1"] = res["macro_f1"]
        if split == "test":
            for name in NAMES:
                row[f"test_f1_{name}"] = res["table"].loc[name, "f1"]

    summary_path = data_dir / "summary.csv"
    # 여러 설정을 동시에 돌릴 때 summary.csv를 동시에 고치지 않도록 잠근다 (Linux/macOS)
    with open(data_dir / ".summary.lock", "w") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame(columns=["setting"])
        summary = summary[summary.setting != setting]                # 같은 이름이면 예전 줄 삭제
        summary = pd.concat([summary, pd.DataFrame([row])], ignore_index=True)
        summary.to_csv(summary_path, index=False)

    if verbose:
        print(f"\n저장: {out}")
    return row


if __name__ == "__main__":
    import tempfile
    from sklearn.metrics import classification_report

    # 검증 1: 손으로 계산한 예시
    #   정답 [0 0 0 1 1 2 2 3], 예측 [0 0 1 1 1 3 2 2]
    #   World    P=2/2 R=2/3 → F1 0.8      Sports  P=2/3 R=2/2 → F1 0.8
    #   Business P=1/2 R=1/2 → F1 0.5      Sci/Tech P=0  R=0   → F1 0
    #   accuracy 5/8 = 0.625, macro F1 = (0.8 + 0.8 + 0.5 + 0) / 4 = 0.525
    res = evaluate([0, 0, 0, 1, 1, 2, 2, 3], [0, 0, 1, 1, 1, 3, 2, 2], title="검증 1: 손계산 예시")
    assert np.isclose(res["accuracy"], 0.625)
    assert np.allclose(res["table"].loc[NAMES, "f1"], [0.8, 0.8, 0.5, 0.0])
    assert np.isclose(res["macro_f1"], 0.525)
    assert (res["confusion"].values == [[2, 1, 0, 0], [0, 2, 0, 0], [0, 0, 1, 1], [0, 0, 1, 0]]).all()
    print("→ 검증 1 통과")

    # 검증 2: sklearn classification_report와 같은 값인지 (무작위 1,000개)
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 4, 1000)
    y_pred = np.where(rng.random(1000) < 0.7, y_true, rng.integers(0, 4, 1000))
    res = evaluate(y_true, y_pred, verbose=False)
    ref = classification_report(y_true, y_pred, target_names=NAMES, output_dict=True)
    for name in NAMES + ["macro avg", "weighted avg"]:
        for ours, theirs in [("precision", "precision"), ("recall", "recall"), ("f1", "f1-score")]:
            assert np.isclose(res["table"].loc[name, ours], ref[name][theirs])
    assert np.isclose(res["accuracy"], ref["accuracy"])
    print("\n→ 검증 2 통과: sklearn classification_report와 일치")

    # 검증 3: save_run 저장 형식 (임시 폴더에 저장, 끝나면 자동 삭제)
    with tempfile.TemporaryDirectory() as tmp:
        hist = {"train_loss": [1.0, 0.5], "val_loss": [0.9, 0.6], "train_acc": [0.5, 0.8], "val_acc": [0.55, 0.75]}
        for s in ["baseline", "pool_max", "baseline"]:               # baseline 재저장 → summary 줄 교체
            save_run(1, s, {"lr": 3e-4}, y_true, y_pred, y_true, y_pred, history=hist,
                     root=Path(tmp), verbose=False)
        data = Path(tmp) / "Experiment_1" / "Data"
        files = sorted(p.relative_to(data).as_posix() for p in data.rglob("*")
                       if p.is_file() and not p.name.startswith("."))          # .summary.lock 제외
        summary = pd.read_csv(data / "summary.csv")
        print("\n생성 파일:", files)
        print(summary.round(4).to_string(index=False))
        assert len(files) == 1 + 2 * 6                                # summary + 설정 2개 x 파일 6개
        assert list(summary.setting) == ["pool_max", "baseline"]
        assert pd.read_csv(data / "baseline" / "history.csv").epoch.tolist() == [1, 2]
    print("→ 검증 3 통과: 저장 형식 확인 (임시 폴더 삭제됨)")
