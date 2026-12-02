# -*- coding: utf-8 -*-
"""
[실험 2-1] BERT-large 빈칸 채우기 점수 계산 (학습 없음, PET: Schick & Schütze, arXiv 2001.07676)

하는 일
  1. 기사를 문장 틀(pattern)에 넣어 [MASK]가 하나 있는 문장을 만든다.
     예) "[MASK] News : {기사}"  →  BERT가 [MASK] 자리에 "sports"를 넣을 확률이 높으면 Sports
  2. BERT-large(MLM)가 [MASK] 자리에 후보 단어(verbalizer 후보)가 올 log 확률을 계산해 저장한다.
     가중치는 전혀 바꾸지 않는다 (학습 없음, 추론만).
  3. 보정(calibration)용으로 내용이 없는 입력("N/A", "")의 점수도 같이 저장한다.
  → 무거운 BERT 계산은 여기서 한 번만 한다.
    어떤 단어·패턴·보정을 쓸지는 zero_shot.py가 이 점수로 validation에서 고른다.

저장: Experiment/Results/Experiment_2/Data/scores/{raw|clean}_{validation|test}.npz
      logp (패턴 수, 기사 수, 후보 단어 수), cf_logp (패턴 수, content-free 입력 수, 후보 단어 수), labels, words, patterns
실행 (Assignment 4 폴더에서):
    python Experiment/Code/Experiment_2/score_bert_mlm.py
    SPEED=1 python Experiment/Code/Experiment_2/score_bert_mlm.py   # 기사 128개로 속도만 측정 (저장 안 함)
"""

import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]                          # Assignment 4/
OUT_DIR = ROOT / "Experiment" / "Results" / "Experiment_2" / "Data" / "scores"

MODEL_NAME = "google-bert/bert-large-uncased"
MAX_TEXT_TOKENS = 120      # 기사 부분 최대 토큰 수 (패턴 단어, [CLS], [SEP]를 더해도 약 128)
BATCH_SIZE = 32
VAL_LIMIT = 2000           # 개발(선택)용 validation 개수, 클래스별 균등. None이면 12,000개 전부 (CPU 속도 때문에 줄임: 기사당 약 0.22초)
TEXT_VERSIONS = ["raw", "clean"]   # raw = 원문, clean = Data/data_check.py의 잡음 정리 적용

# 문장 틀: P1~P5는 PET 논문의 AG News 패턴 (제목/본문 구분이 없어 {x} = 기사 전체), P6은 자연어 질문형
PATTERNS = {
    "P1": "[MASK] : {x}",
    "P2": "[MASK] - {x}",
    "P3": "{x} ( [MASK] )",
    "P4": "[MASK] News : {x}",
    "P5": "[ Category : [MASK] ] {x}",
    "P6": "{x} This news is about [MASK] .",
}
# verbalizer 후보 단어 (모두 BERT 사전에 토큰 하나로 있어야 한다). 실제 조합은 zero_shot.py에서 고른다.
CANDIDATES = {
    "World": ["world", "politics", "international", "global", "government", "war", "foreign", "military"],
    "Sports": ["sports", "sport", "game", "games", "football", "baseball", "athletics", "soccer"],
    "Business": ["business", "economy", "finance", "money", "market", "economic", "financial", "company"],
    "Sci/Tech": ["tech", "technology", "science", "computer", "internet", "software", "computing", "space"],
}
CONTENT_FREE = ["N/A", ""]   # 내용 없는 입력 (contextual calibration, Zhao et al. 2021)
SPEED = os.environ.get("SPEED") == "1"


def clean(text):
    """Data/data_check.py의 clean()과 같다: AG News 잡음 제거"""
    text = re.sub(r"&lt;.*?&gt;", " ", text)
    text = re.sub(r"&?#39;", "'", text)
    text = re.sub(r"&quot;|\bquot;", '"', text)
    text = re.sub(r"&?#36;", "$", text)
    text = re.sub(r"&amp;|\bamp;", "&", text)
    text = re.sub(r"&?#\d+;", " ", text)
    text = text.replace("\\", " ")
    return re.sub(r"\s+", " ", text).strip()


torch.manual_seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, "| threads:", torch.get_num_threads())
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME).to(DEVICE).eval()

words = [w for name in CANDIDATES for w in CANDIDATES[name]]
assert len(words) == len(set(words)), "후보 단어 중복"
missing = [w for w in words if w not in tok.vocab]
assert not missing, f"BERT 사전에 한 토큰으로 없는 단어: {missing}"
word_ids = torch.tensor([tok.vocab[w] for w in words])


def truncate(text):
    """기사 부분을 MAX_TEXT_TOKENS 토큰으로 자른다 (패턴의 [MASK]가 잘리지 않도록 기사만 자름)"""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return text if len(ids) <= MAX_TEXT_TOKENS else tok.decode(ids[:MAX_TEXT_TOKENS])


@torch.inference_mode()
def score(texts, template):
    """각 기사에 대해 [MASK] 자리 후보 단어들의 log 확률 (기사 수, 후보 단어 수)"""
    filled = [template.replace("{x}", t) for t in texts]
    order = np.argsort([len(s) for s in filled])                    # 길이순으로 묶어 padding을 줄인다 (속도)
    out = np.zeros((len(texts), len(words)), dtype=np.float32)
    for start in range(0, len(texts), BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        enc = tok([filled[i] for i in idx], return_tensors="pt", padding=True).to(DEVICE)
        mask_pos = enc["input_ids"] == tok.mask_token_id
        assert (mask_pos.sum(dim=1) == 1).all(), "문장마다 [MASK]가 정확히 하나여야 한다"
        hidden = model.bert(**enc).last_hidden_state[mask_pos]     # (B, 1024): [MASK] 위치만
        logp = model.cls(hidden).log_softmax(dim=-1)[:, word_ids.to(DEVICE)]
        out[idx] = logp.float().cpu().numpy()
    return out


val_df = pd.read_csv(ROOT / "Data" / "validation.csv")
test_df = pd.read_csv(ROOT / "Data" / "test.csv")
if VAL_LIMIT is not None:
    val_df = val_df.groupby("label").head(VAL_LIMIT // 4)          # 파일 순서(이미 섞임)대로 클래스별 500개

if SPEED:
    texts = [truncate(t) for t in val_df.text[:128]]
    start = time.time()
    score(texts, PATTERNS["P4"])
    per = (time.time() - start) / len(texts)
    n_total = len(TEXT_VERSIONS) * len(PATTERNS) * (len(val_df) + len(test_df))
    print(f"{per * 1000:.0f} ms / 기사  →  전체 {n_total:,}회 예상 {per * n_total / 60:.0f}분")
    sys.exit()

OUT_DIR.mkdir(parents=True, exist_ok=True)
for version in TEXT_VERSIONS:
    for split, df in [("validation", val_df), ("test", test_df)]:
        texts = [truncate(clean(t) if version == "clean" else t) for t in df.text]
        logp = np.zeros((len(PATTERNS), len(texts), len(words)), dtype=np.float32)
        cf_logp = np.zeros((len(PATTERNS), len(CONTENT_FREE), len(words)), dtype=np.float32)
        for p, (name, template) in enumerate(PATTERNS.items()):
            start = time.time()
            logp[p] = score(texts, template)
            cf_logp[p] = score(CONTENT_FREE, template)
            print(f"{version:5} {split:10} {name}: {len(texts):,}개 {time.time() - start:.0f}s", flush=True)
        np.savez(OUT_DIR / f"{version}_{split}.npz", logp=logp, cf_logp=cf_logp, labels=df.label.values,
                 words=np.array(words), patterns=np.array(list(PATTERNS)), templates=np.array(list(PATTERNS.values())),
                 classes=np.array([c for c in CANDIDATES for _ in CANDIDATES[c]]))
        print("saved", OUT_DIR / f"{version}_{split}.npz", flush=True)
