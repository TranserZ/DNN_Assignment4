# -*- coding: utf-8 -*-
"""
[실험 2-2] BERT-large 학습 없는 분류: 방법 개발 (validation으로 선택) → test 기록

입력: Experiment/Results/Experiment_2/Data/scores/{raw|clean}_{validation|test}.npz   (score_bert_mlm.py 결과)

하는 일
  저장된 [MASK] 후보 단어 점수로 여러 방법을 비교한다. BERT를 다시 돌리지 않으므로 몇 초면 끝난다.
  모든 선택은 validation(2,000개)으로만 하고, test는 고른 방법의 점수를 기록만 한다.
  단계마다 validation 정확도가 더 좋아질 때만 바꾼다 (greedy, 같으면 그대로 둠).
    단계 1  패턴          : PET 단어(world / sports / business / tech), 원문, 보정 없음 → 패턴 6개 중 최고 1개
    단계 2  verbalizer    : 클래스당 1단어(PET) vs 4단어 vs 후보 8단어 전부 (클래스 점수 = 단어들의 평균 확률)
    단계 3  보정          : 없음 vs content-free("N/A", "" 입력의 점수로 나눔, Zhao et al. 2021)
                            vs validation 평균 (라벨 없이 validation 기사들의 평균 예측으로 나눔)
    단계 4  텍스트        : 원문 vs 잡음 정리(clean)
    단계 5  패턴 앙상블   : 최고 1개 vs 상위 3개 평균 vs 6개 전부 평균
  (단계 2~4는 선택지마다 가장 좋은 패턴을 다시 고른 뒤 비교한다)

출력: Experiment/Results/Experiment_2/Data/
      dev_grid_val.csv   모든 (텍스트, verbalizer, 보정, 패턴 1개) 조합의 validation 점수
      dev_steps.csv      단계별로 비교한 선택지와 validation 점수, 선택 결과
      step{N}_.../ + summary.csv   단계별 최종 선택의 val/test 점수 (evaluate.save_run)
실행 (Assignment 4 폴더에서): python Experiment/Code/Experiment_2/zero_shot.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]                          # Assignment 4/
sys.path.append(str(ROOT / "Experiment" / "Code"))
from evaluate import NAMES, evaluate, save_run                      # noqa: E402

RESULTS_ROOT = Path(os.environ.get("RESULTS_ROOT", ROOT / "Experiment" / "Results"))   # 테스트용으로 바꿀 수 있음
DATA = RESULTS_ROOT / "Experiment_2" / "Data"
SCORES = DATA / "scores"
MODEL_NAME = "google-bert/bert-large-uncased"
CALIBRATIONS = ["none", "content_free", "val_prior"]

# ----------------------------------------------------------------------
# 1. 점수 불러오기
# ----------------------------------------------------------------------
TEXTS = [t for t in ["raw", "clean"]
         if (SCORES / f"{t}_validation.npz").exists() and (SCORES / f"{t}_test.npz").exists()]
assert TEXTS, f"{SCORES}에 점수 파일이 없다. 먼저 score_bert_mlm.py를 실행한다."
data = {}
for text in TEXTS:
    for split in ["validation", "test"]:
        z = np.load(SCORES / f"{text}_{split}.npz")
        data[(text, split)] = {k: z[k] for k in z.files}
ref = data[(TEXTS[0], "validation")]
WORDS, CLASSES, PATTERNS = ([str(x) for x in ref[k]] for k in ["words", "classes", "patterns"])
TEMPLATES = dict(zip(PATTERNS, [str(t) for t in ref["templates"]]))
for (text, split), d in data.items():                               # 모든 파일이 같은 구성인지 확인
    assert list(d["words"]) == WORDS and list(d["patterns"]) == PATTERNS
    assert (d["labels"] == data[(TEXTS[0], split)]["labels"]).all()
LABELS = {split: data[(TEXTS[0], split)]["labels"] for split in ["validation", "test"]}
print("텍스트:", TEXTS, "| 패턴:", PATTERNS, "| validation", len(LABELS["validation"]), "/ test", len(LABELS["test"]))

VERBALIZERS = {
    "pet": {"World": ["world"], "Sports": ["sports"], "Business": ["business"], "Sci/Tech": ["tech"]},
    "multi4": {"World": ["world", "politics", "international", "government"],
               "Sports": ["sports", "sport", "game", "football"],
               "Business": ["business", "economy", "finance", "market"],
               "Sci/Tech": ["tech", "technology", "science", "computer"]},
    "all8": {c: [w for w, k in zip(WORDS, CLASSES) if k == c] for c in NAMES},
}


# ----------------------------------------------------------------------
# 2. 점수 → 예측
# ----------------------------------------------------------------------
def logsumexp(x, axis):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def class_logp(logp, verbalizer):
    """후보 단어 log 확률 (..., 단어 수) → 4개 클래스로 정규화한 log 확률 (..., 4)
    클래스 점수 = 그 클래스 단어들의 평균 확률 (단어 수가 달라도 공평하게)"""
    scores = np.stack([logsumexp(logp[..., [WORDS.index(w) for w in verbalizer[c]]], -1) - np.log(len(verbalizer[c]))
                       for c in NAMES], axis=-1)
    return scores - logsumexp(scores, -1)[..., None]


def mean_logp(q):
    """(패턴, 기사, 4) → 기사 평균 확률의 log (패턴, 1, 4): 보정에서 나눌 '기본 선호도'"""
    return (logsumexp(q, 1) - np.log(q.shape[1]))[:, None, :]


def class_scores(text, split, verbalizer, calibration):
    """(패턴 수, 기사 수, 4) 보정까지 적용한 클래스 점수"""
    v = VERBALIZERS[verbalizer]
    q = class_logp(data[(text, split)]["logp"], v)
    if calibration == "content_free":       # 내용 없는 입력에서도 나오는 선호를 뺀다
        q = q - mean_logp(class_logp(data[(text, split)]["cf_logp"], v))
    elif calibration == "val_prior":        # validation 기사 전체의 평균 예측을 뺀다 (라벨은 쓰지 않음)
        q = q - mean_logp(class_logp(data[(text, "validation")]["logp"], v))
    return q


def predict(state, split):
    q = class_scores(state["text"], split, state["verbalizer"], state["calibration"])
    return q[[PATTERNS.index(p) for p in state["patterns"]]].mean(axis=0).argmax(axis=-1)


def val_acc(state):
    return float((predict(state, "validation") == LABELS["validation"]).mean())


def best_pattern(state):
    accs = {p: val_acc({**state, "patterns": [p]}) for p in PATTERNS}
    best = max(accs, key=accs.get)
    return best, accs[best]


# ----------------------------------------------------------------------
# 3. 전체 조합 표 (validation)
# ----------------------------------------------------------------------
rows = []
for text in TEXTS:
    for verb in VERBALIZERS:
        for calib in CALIBRATIONS:
            for p in PATTERNS:
                res = evaluate(LABELS["validation"], predict(dict(text=text, verbalizer=verb, calibration=calib,
                                                                  patterns=[p]), "validation"), verbose=False)
                rows.append([text, verb, calib, p, res["accuracy"], res["macro_f1"]])
grid = pd.DataFrame(rows, columns=["text", "verbalizer", "calibration", "pattern", "val_acc", "val_macro_f1"])
grid.to_csv(DATA / "dev_grid_val.csv", index=False)
print("\n[보정 없음, 원문] 패턴 x verbalizer validation 정확도")
print(grid[(grid.text == TEXTS[0]) & (grid.calibration == "none")]
      .pivot(index="pattern", columns="verbalizer", values="val_acc").round(4))

# ----------------------------------------------------------------------
# 4. 단계별 방법 개발 (greedy, validation 기준)
# ----------------------------------------------------------------------
step_rows, steps = [], []
state = {"text": "raw" if "raw" in TEXTS else TEXTS[0], "verbalizer": "pet", "calibration": "none", "patterns": None}

# 단계 1: 패턴
for p in PATTERNS:
    step_rows.append(["step1_pattern", p, p, val_acc({**state, "patterns": [p]})])
state["patterns"] = [best_pattern(state)[0]]
for r in step_rows:
    r.append(r[1] == state["patterns"][0])
steps.append(("step1_pattern", dict(state)))

# 단계 2~4: verbalizer, 보정, 텍스트 (선택지마다 최고 패턴을 다시 고름)
for step, key, options in [("step2_verbalizer", "verbalizer", list(VERBALIZERS)),
                           ("step3_calibration", "calibration", CALIBRATIONS),
                           ("step4_text", "text", TEXTS)]:
    if len(options) < 2:
        print(f"{step}: 선택지가 하나뿐이라 건너뜀 ({options})")
        continue
    results = {o: best_pattern({**state, key: o}) for o in options}
    chosen = max(options, key=lambda o: (results[o][1], o == state[key]))    # 같으면 지금 것 유지
    for o in options:
        step_rows.append([step, o, results[o][0], results[o][1], o == chosen])
    state[key], state["patterns"] = chosen, [results[chosen][0]]
    steps.append((step, dict(state)))

# 단계 5: 패턴 앙상블
ranked = sorted(PATTERNS, key=lambda p: val_acc({**state, "patterns": [p]}), reverse=True)
options = {"top1": ranked[:1], "top3": ranked[:3], "all": ranked}
accs = {o: val_acc({**state, "patterns": ps}) for o, ps in options.items()}
chosen = max(options, key=lambda o: (accs[o], o == "top1"))
for o, ps in options.items():
    step_rows.append(["step5_ensemble", o, "+".join(ps), accs[o], o == chosen])
state["patterns"] = options[chosen]
steps.append(("step5_ensemble", dict(state)))

dev = pd.DataFrame(step_rows, columns=["step", "option", "patterns", "val_acc", "chosen"])
dev.to_csv(DATA / "dev_steps.csv", index=False)
print("\n단계별 비교 (validation)")
print(dev.round(4).to_string(index=False))

# ----------------------------------------------------------------------
# 5. 단계별 선택 결과 저장 (val + test)
# ----------------------------------------------------------------------
for name, s in steps:
    config = {
        "setting": name, "model": MODEL_NAME, "training": "none (zero-shot, weights unchanged)",
        "method": "PET-style cloze: [MASK] word probabilities -> class", "text": s["text"],
        "verbalizer": s["verbalizer"], "verbalizer_words": VERBALIZERS[s["verbalizer"]],
        "calibration": s["calibration"], "patterns": {p: str(TEMPLATES[p]) for p in s["patterns"]},
        "selection": "greedy on validation accuracy", "val_size": int(len(LABELS["validation"])),
        "test_size": int(len(LABELS["test"])),
    }
    save_run(2, name, config, LABELS["validation"], predict(s, "validation"),
             LABELS["test"], predict(s, "test"), root=RESULTS_ROOT, verbose=False)
summary = pd.read_csv(DATA / "summary.csv")
print("\n단계별 최종 선택의 점수")
print(summary.round(4).to_string(index=False))
print("\n최종 방법:", steps[-1][1])
