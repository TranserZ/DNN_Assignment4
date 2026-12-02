# -*- coding: utf-8 -*-
"""
[0단계] AG News 데이터 확인 + train / validation / test 분할

하는 일
  1. HuggingFace에서 AG News를 받아 train의 10%를 validation으로 떼어낸다
     (클래스 비율 유지 = stratified, seed 42 → 수업 코드와 같은 방식)
  2. 세 split을 Assignment 4/Data/ 에 csv로 저장한다 → 실험 1~3이 모두 같은 split을 쓴다
  3. 데이터 분석 수치를 Data/Analysis/ 에 저장하고 화면에 출력한다
     (그래프: Data/plot_data_check.py → Data/Analysis/Figure/)

분석 결과 정리: Data/DataAnalysis.md
실행 (Assignment 4 폴더에서): python Data/data_check.py   # CPU 약 1~2분
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]                       # Assignment 4/  (이 파일 위치: Assignment 4/Data/)
DATA_DIR = ROOT / "Data"
OUT_DIR = DATA_DIR / "Analysis"                                 # 분석 수치 저장 위치
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
VAL_RATIO = 0.1
BERT_NAME = "google-bert/bert-large-uncased"   # 실험 2 모델 (bert-base-uncased와 단어 사전이 같다)
NAMES = ["World", "Sports", "Business", "Sci/Tech"]
MIN_DF = 100                                   # 단어 분석: 최소 이만큼의 문서에 나온 단어만 본다
summary = {}


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ----------------------------------------------------------------------
# 1. 불러오기 + 분할 + 저장
# ----------------------------------------------------------------------
section("1. 불러오기 + 분할 + 저장")
ag = load_dataset("fancyzhx/ag_news")
assert ag["train"].features["label"].names == NAMES
split = ag["train"].train_test_split(test_size=VAL_RATIO, seed=SEED, stratify_by_column="label")
dfs = {
    "train": split["train"].to_pandas(),
    "validation": split["test"].to_pandas(),
    "test": ag["test"].to_pandas(),
}
for name, df in dfs.items():
    path = DATA_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    assert pd.read_csv(path)["text"].equals(df["text"])          # csv로 저장해도 글자가 안 바뀌는지 확인
    print(f"Data/{name}.csv 저장: {len(df):,}개")
train = dfs["train"]

# ----------------------------------------------------------------------
# 2. 클래스 분포
# ----------------------------------------------------------------------
section("2. 클래스 분포")
counts = pd.DataFrame({name: df["label"].value_counts().sort_index() for name, df in dfs.items()})
counts.index = NAMES
counts.to_csv(OUT_DIR / "class_counts.csv")
print(counts)


# ----------------------------------------------------------------------
# 3. 토크나이저 / 잡음 제거 함수
# ----------------------------------------------------------------------
def lab_tokenize(text):
    """수업 코드(transformer.py)와 같은 토크나이저: 소문자 + 단어/구두점 분리"""
    text = re.sub(r"<br\s*/?>", " ", text.lower())
    return re.findall(r"\w+|[^\w\s]", text)


def clean(text):
    """AG News 잡음 제거 (분석용, 실험 1 토크나이저 수정 후보)"""
    text = re.sub(r"&lt;.*?&gt;", " ", text)        # 이스케이프된 HTML 태그 (주식 시세 링크 등)
    text = re.sub(r"&?#39;", "'", text)              # 작은따옴표
    text = re.sub(r"&quot;|\bquot;", '"', text)      # 큰따옴표
    text = re.sub(r"&?#36;", "$", text)              # 달러
    text = re.sub(r"&amp;|\bamp;", "&", text)        # &
    text = re.sub(r"&?#\d+;", " ", text)             # 나머지 숫자 entity
    text = text.replace("\\", " ")                   # 줄바꿈 자리 / \$ 이스케이프
    return re.sub(r"\s+", " ", text).strip()


tok = {name: [lab_tokenize(t) for t in df["text"]] for name, df in dfs.items()}
tok_clean = {name: [lab_tokenize(clean(t)) for t in df["text"]] for name, df in dfs.items()}
bert = AutoTokenizer.from_pretrained(BERT_NAME)

# ----------------------------------------------------------------------
# 4. 길이 분포
# ----------------------------------------------------------------------
section("4. 길이 분포")
rows = []
for name, df in dfs.items():
    ids_raw = bert(list(df["text"]))["input_ids"]                            # [CLS], [SEP] 포함
    ids_clean = bert([clean(t) for t in df["text"]])["input_ids"]
    rows.append(pd.DataFrame({
        "split": name,
        "label": df["label"],
        "chars": df["text"].str.len(),
        "lab_tokens": [len(t) for t in tok[name]],
        "lab_tokens_clean": [len(t) for t in tok_clean[name]],
        "bert_tokens": [len(i) for i in ids_raw],
        "bert_tokens_clean": [len(i) for i in ids_clean],
    }))
    if name == "train":
        unk = sum(i.count(bert.unk_token_id) for i in ids_raw)
        summary["bert_unk_rate_train_%"] = round(100 * unk / sum(len(i) for i in ids_raw), 4)
lengths = pd.concat(rows, ignore_index=True)
lengths.to_csv(OUT_DIR / "lengths.csv", index=False)

measures = ["chars", "lab_tokens", "lab_tokens_clean", "bert_tokens", "bert_tokens_clean"]
stat_rows = []
for group, sub in [("all splits", lengths)] + [(s, g) for s, g in lengths.groupby("split", sort=False)] + \
        [(f"train/{NAMES[c]}", g) for c, g in lengths[lengths.split == "train"].groupby("label")]:
    for m in measures:
        v = sub[m]
        stat_rows.append([group, m, v.mean(), v.median(), v.quantile(0.95), v.quantile(0.99), v.min(), v.max()])
length_stats = pd.DataFrame(stat_rows, columns=["group", "measure", "mean", "median", "p95", "p99", "min", "max"])
length_stats.to_csv(OUT_DIR / "length_stats.csv", index=False)
print(length_stats.round(1).to_string(index=False))

tr_len = lengths[lengths.split == "train"]
trunc = {f"lab_tokens>{L}": round(float(100 * (tr_len.lab_tokens > L).mean()), 2) for L in [32, 48, 64, 96, 128]}
trunc.update({f"bert_tokens>{L}": round(float(100 * (tr_len.bert_tokens > L).mean()), 2) for L in [64, 96, 128, 256]})
summary["truncated_%_train"] = trunc
print("\n잘리는 비율(%, train):", trunc)

# ----------------------------------------------------------------------
# 5. 잡음 (HTML entity, 백슬래시 등)
# ----------------------------------------------------------------------
section("5. 잡음")
NOISE = {
    "#39; (')": r"#39;",
    'quot; (")': r"quot;",
    "#36; ($)": r"#36;",
    "&lt;...&gt; (HTML tag)": r"&lt;",
    "other #NN;": r"#(?!39;|36;)\d+;",
    "backslash": r"\\",
    "http / www": r"http|www\.",
    "ends with ...": r"\.\.\.\s*$",
}
noise = pd.DataFrame(
    {k: [100 * train.text[train.label == c].str.contains(p, regex=True).mean() for c in range(4)]
        + [100 * train.text.str.contains(p, regex=True).mean()] for k, p in NOISE.items()},
    index=NAMES + ["All"],
).T
noise.to_csv(OUT_DIR / "noise.csv")
print("잡음이 들어있는 문서 비율(%, train)\n", noise.round(1))

raw_total = sum(len(t) for t in tok["train"])
clean_total = sum(len(t) for t in tok_clean["train"])
summary["noise_extra_token_share_%"] = round(100 * (raw_total - clean_total) / raw_total, 2)
print(f"\n수업 토크나이저 기준, 잡음 때문에 늘어난 토큰 비율: {summary['noise_extra_token_share_%']}%")

freq_raw = Counter(w for toks in tok["train"] for w in toks)
top_raw = freq_raw.most_common(30)
summary["top30_lab_tokens_raw"] = [[w, n] for w, n in top_raw]
print("가장 흔한 토큰 30개 (원문):", [w for w, _ in top_raw])

# ----------------------------------------------------------------------
# 6. 괄호 태그 (출처 표기: (Reuters), (AP) ...) 와 클래스의 관계
# ----------------------------------------------------------------------
section("6. 괄호 태그 (출처)")
TAG_RE = re.compile(r"\(([^()]{2,30})\)")
tag_cnt = defaultdict(lambda: np.zeros(4, dtype=int))
for text, y in zip(train.text, train.label):
    for m in set(TAG_RE.findall(text)):
        tag_cnt[m][y] += 1
tags = pd.DataFrame([[m, *c] for m, c in tag_cnt.items()], columns=["tag"] + NAMES)
tags["total"] = tags[NAMES].sum(axis=1)
tags["purity_%"] = 100 * tags[NAMES].max(axis=1) / tags["total"]
tags["major"] = tags[NAMES].idxmax(axis=1)
tags = tags.sort_values("total", ascending=False).reset_index(drop=True)
tags.head(40).to_csv(OUT_DIR / "source_tags.csv", index=False)
print(tags.head(25).round(1).to_string(index=False))
summary["train_docs_with_paren_tag_%"] = round(float(100 * train.text.map(lambda t: bool(TAG_RE.search(t))).mean()), 2)
print("괄호 태그가 있는 문서 비율(%, train):", summary["train_docs_with_paren_tag_%"])


def tag_rule(min_count, min_purity):
    """validation 문서에서 '아는 태그'가 보이면 그 태그의 최다 클래스로 예측하는 규칙 (모델 아님)"""
    rule = tags[(tags.total >= min_count) & (tags["purity_%"] >= min_purity)].set_index("tag")
    val = dfs["validation"]
    hit = correct = 0
    for text, y in zip(val.text, val.label):
        found = [m for m in TAG_RE.findall(text) if m in rule.index]
        if found:
            best = max(found, key=lambda m: rule.loc[m, "total"])   # 가장 흔한 태그 사용
            hit += 1
            correct += NAMES.index(rule.loc[best, "major"]) == y
    return {"rule_tags": len(rule), "val_coverage_%": round(100 * hit / len(val), 2),
            "accuracy_on_covered_%": round(100 * correct / max(hit, 1), 2)}


summary["tag_rule_any(count>=30)"] = tag_rule(30, 0)
summary["tag_rule_pure(count>=30,purity>=90)"] = tag_rule(30, 90)
print("태그 규칙:", summary["tag_rule_any(count>=30)"], summary["tag_rule_pure(count>=30,purity>=90)"])

# ----------------------------------------------------------------------
# 7. 단어 사전 커버리지 (수업 코드 방식: train에서 많이 나온 순서로 사전 구성)
# ----------------------------------------------------------------------
section("7. 단어 사전 커버리지")
order = [w for w, _ in freq_raw.most_common()]
summary["train_vocab_types"] = len(order)
summary["train_hapax_types_%"] = round(100 * sum(1 for n in freq_raw.values() if n == 1) / len(order), 2)
cov_rows = []
for size in [2_000, 5_000, 10_000, 20_000, 30_000, 50_000, len(order) + 2]:
    vocab = set(order[:size - 2])                                  # <pad>, <unk> 2자리 포함 (수업 코드와 동일)
    for name in ["train", "validation", "test"]:
        unk = sum(1 for toks in tok[name] for w in toks if w not in vocab)
        total = sum(len(toks) for toks in tok[name])
        docs = np.mean([any(w not in vocab for w in toks) for toks in tok[name]])
        cov_rows.append([size, name, 100 * unk / total, 100 * docs])
coverage = pd.DataFrame(cov_rows, columns=["vocab_size", "split", "unk_token_%", "docs_with_unk_%"])
coverage.to_csv(OUT_DIR / "vocab_coverage.csv", index=False)
print(coverage.round(2).to_string(index=False))
print(f"train 단어 종류: {len(order):,}개, 그중 1번만 나온 단어: {summary['train_hapax_types_%']}%")

# ----------------------------------------------------------------------
# 8. 클래스별 핵심 단어 / 여러 클래스에 걸친 단어 (잡음 제거 후, 불용어 제외, 문서 빈도 기준)
# ----------------------------------------------------------------------
section("8. 클래스별 단어")
STOP = set(ENGLISH_STOP_WORDS)
word_df = defaultdict(lambda: np.zeros(4, dtype=int))
word_tf = defaultdict(lambda: np.zeros(4, dtype=int))
for toks, y in zip(tok_clean["train"], train.label):
    words = [w for w in toks if w.isalpha() and len(w) > 1 and w not in STOP]
    for w in words:
        word_tf[w][y] += 1
    for w in set(words):
        word_df[w][y] += 1
words = pd.DataFrame([[w, *c] for w, c in word_df.items()], columns=["word"] + NAMES)
words["total"] = words[NAMES].sum(axis=1)
words = words[words.total >= MIN_DF].copy()
shares = words[NAMES].div(words.total, axis=0)
words["purity_%"] = 100 * shares.max(axis=1)
words["major"] = shares.idxmax(axis=1)

top_rows = []
for name in NAMES:
    sub = words[(words.major == name) & (words["purity_%"] >= 90)].sort_values(name, ascending=False).head(15)
    for _, r in sub.iterrows():
        top_rows.append([name, r.word, r[name], r.total, r["purity_%"]])
top_words = pd.DataFrame(top_rows, columns=["class", "word", "docs_in_class", "docs_total", "purity_%"])
top_words.to_csv(OUT_DIR / "top_words.csv", index=False)
for name in NAMES:
    print(f"{name:9}", ", ".join(top_words[top_words["class"] == name].word))

shared_rows = []
summary["shared_word_count(both>=30%)"] = {}
for a in range(4):
    for b in range(a + 1, 4):
        both = words[(shares[NAMES[a]] >= 0.3) & (shares[NAMES[b]] >= 0.3)].sort_values("total", ascending=False)
        summary["shared_word_count(both>=30%)"][f"{NAMES[a]}-{NAMES[b]}"] = len(both)
        for _, r in both.head(15).iterrows():
            shared_rows.append([f"{NAMES[a]}-{NAMES[b]}", r.word, r.total,
                                100 * r[NAMES[a]] / r.total, 100 * r[NAMES[b]] / r.total])
shared = pd.DataFrame(shared_rows, columns=["pair", "word", "docs_total", "share_a_%", "share_b_%"])
shared.to_csv(OUT_DIR / "shared_words.csv", index=False)
print(f"\n두 클래스에 30% 이상씩 걸친 단어 개수 (문서 {MIN_DF}개 이상 단어 {len(words):,}개 중):",
      summary["shared_word_count(both>=30%)"])
for pair, g in shared.groupby("pair"):
    print(f"  {pair:18}", ", ".join(g.word.head(10)))

# 클래스끼리 단어 분포가 얼마나 비슷한지 (cosine similarity)
vocab_words = [w for w, c in word_df.items() if c.sum() >= 5]
mat = np.array([word_tf[w] for w in vocab_words], dtype=float).T        # (4, 단어 수)
mat /= np.linalg.norm(mat, axis=1, keepdims=True)
sim = pd.DataFrame(mat @ mat.T, index=NAMES, columns=NAMES)
sim.to_csv(OUT_DIR / "class_similarity.csv")
print("\n클래스 단어 분포 cosine similarity\n", sim.round(3))

# ----------------------------------------------------------------------
# 9. 중복 / 누수 확인
# ----------------------------------------------------------------------
section("9. 중복 / 누수")


def norm(text):
    return re.sub(r"[^a-z0-9]", "", clean(text).lower())


for kind, f in [("exact", lambda t: t), ("normalized", norm)]:
    keys = {name: [f(t) for t in df.text] for name, df in dfs.items()}
    train_keys = keys["train"]
    labels = defaultdict(set)
    for k, y in zip(train_keys, train.label):
        labels[k].add(y)
    conflict_pairs = Counter("-".join(NAMES[y] for y in sorted(s)) for s in labels.values() if len(s) > 1)
    summary[f"dup_{kind}"] = {
        "train_extra_copies": len(train_keys) - len(set(train_keys)),
        "train_conflicting_label_groups": sum(conflict_pairs.values()),
        "conflict_pairs": dict(conflict_pairs.most_common()),
        "validation_in_train": sum(k in labels for k in keys["validation"]),
        "test_in_train": sum(k in labels for k in keys["test"]),
        "test_in_train_same_label": sum(k in labels and y in labels[k] for k, y in zip(keys["test"], dfs["test"].label)),
        "test_extra_copies": len(keys["test"]) - len(set(keys["test"])),
    }
    print(kind, summary[f"dup_{kind}"])

# ----------------------------------------------------------------------
# 10. BERT 관련 (실험 2, 3 준비)
# ----------------------------------------------------------------------
section("10. BERT 토크나이저")
CANDIDATES = ["world", "politics", "international", "global", "war", "government",
              "sports", "sport", "game", "football", "athletics",
              "business", "economy", "finance", "money", "market", "company",
              "technology", "science", "tech", "computer", "internet", "software", "computing"]
summary["bert_single_token_words"] = {w: w in bert.vocab for w in CANDIDATES}
summary["bert_vocab_size"] = len(bert.vocab)
print("BERT 단어 사전에 한 토큰으로 있는 후보 단어:", summary["bert_single_token_words"])
print("BERT [UNK] 비율(%, train):", summary["bert_unk_rate_train_%"])

summary["sizes"] = {name: len(df) for name, df in dfs.items()}
summary["char_len_train"] = {"min": int(tr_len.chars.min()), "median": float(tr_len.chars.median()),
                             "max": int(tr_len.chars.max())}
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print("\n저장 완료:", OUT_DIR)
