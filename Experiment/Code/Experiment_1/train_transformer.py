# -*- coding: utf-8 -*-
"""
[실험 1] 수업 Transformer (lab10, week13)로 AG News 4클래스 분류

수업 코드(Docs/Backup/transformer.py)에서 바꾼 점
  1. 데이터: IMDb → Data/train.csv, validation.csv, test.csv (0단계에서 만든 split)
  2. 출력 클래스: 2 → 4
  3. 결과 저장: Experiment/Code/evaluate.py 의 save_run()
     → Experiment/Results/Experiment_1/Data/{SETTING}/  (그림은 Results/Experiment_1/Code/plot_experiment1.py)
  4. 삭제: self-attention 장난감 예시, predict_sentiment, 그래프 그리기
  5. 추가: epoch별 학습 시간 기록, 가장 좋은 epoch 번호 기록
  6. 학습 길이: 수업의 5 epoch 고정 → 최대 15 epoch + early stopping (2026-12-02)
     - validation loss가 PATIENCE(2)번 연속 좋아지지 않으면 멈추고, 가장 좋았던 epoch의 가중치를 쓴다
     - 이유: 수업 설정(5 epoch)은 validation loss가 끝까지 내려가는 중이었다 (= 덜 학습됨).
       덜 학습된 상태로 비교하면 '빨리 배우는 설정'이 이기므로, 모든 설정을 충분히 학습시킨 뒤 비교한다.
     - 수업 설정 그대로(5 epoch, early stopping 없음)의 결과는 Results/Experiment_1/Data/lab_5epoch/ 에 참고로 남겨 둠
토크나이저, 모델 구조, 그 밖의 학습 설정은 수업 코드와 같다.

수정안(ablation) 옵션 (2026-12-02 추가, 기본값 = baseline = 수업 코드와 동일)
  - CLEAN_TEXT : 토큰화 전에 AG News 잡음 정리 (Data/data_check.py 의 clean()과 동일)      기본 0
  - VOCAB_LIMIT: 단어 사전 크기 (특수 토큰 포함)                                          기본 20000
  - POOLING    : mean(수업) | max | cls(맨 앞 <cls> 토큰) | attn(학습되는 attention pooling)  기본 mean
  - SEED       : 난수 seed                                                              기본 42
  - NUM_THREADS: CPU 스레드 수 (같은 비교 안에서는 모든 설정을 같은 값으로 돌린다)           기본 torch 기본값
  파일을 고치지 않고 환경변수로 바꿀 수 있어서, 여러 설정을 동시에 돌릴 수 있다.

실행 (Assignment 4 폴더에서):
    python Experiment/Code/Experiment_1/train_transformer.py                       # baseline
    SETTING=pool_max POOLING=max python Experiment/Code/Experiment_1/train_transformer.py
    SMOKE=1 python Experiment/Code/Experiment_1/train_transformer.py   # 동작 확인: train 2,000개, 1 epoch, 결과는 임시 폴더
    전체 실행 목록: Experiment/Code/Experiment_1/run_all.sh
"""

import copy
import os
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]                          # Assignment 4/
sys.path.append(str(ROOT / "Experiment" / "Code"))
from evaluate import NAMES, RESULTS, save_run                       # noqa: E402

print("PyTorch:", torch.__version__)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
print("Device:", DEVICE)

env = os.environ.get
SETTING = env("SETTING", "baseline")              # 결과 폴더 이름
CLEAN_TEXT = env("CLEAN_TEXT", "0") == "1"         # 수정안 A: 잡음 정리
VOCAB_LIMIT = int(env("VOCAB_LIMIT", 20_000))      # 수정안 B: includes special tokens
POOLING = env("POOLING", "mean")                   # 수정안 C: mean | max | cls | attn
SEED = int(env("SEED", 42))
if env("NUM_THREADS"):
    torch.set_num_threads(int(env("NUM_THREADS")))
assert POOLING in ("mean", "max", "cls", "attn")
print(f"Setting: {SETTING} | clean={CLEAN_TEXT} vocab={VOCAB_LIMIT} pooling={POOLING} seed={SEED} "
      f"threads={torch.get_num_threads()}")

torch.manual_seed(SEED)

MAX_LEN = 128
BATCH_SIZE = 32
EMBED_SIZE = 128
NUM_HEADS = 4              # EMBED_SIZE must be divisible by NUM_HEADS
NUM_LAYERS = 2
FF_SIZE = 256
DROPOUT = 0.1
LEARNING_RATE = 3e-4
EPOCHS = 15                # 최대 epoch (수업 코드: 5). early stopping으로 더 일찍 멈출 수 있다
PATIENCE = 2               # validation loss가 이 횟수만큼 연속으로 좋아지지 않으면 학습을 멈춘다
TRAIN_LIMIT = None         # e.g. 2000 for a quick smoke test; None uses all
NUM_CLASSES = len(NAMES)   # 4
assert EMBED_SIZE % NUM_HEADS == 0

SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    TRAIN_LIMIT, EPOCHS = 2000, 1

"""## 1. 데이터 불러오기 (0단계에서 만든 split)"""

train_df = pd.read_csv(ROOT / "Data" / "train.csv")
val_df = pd.read_csv(ROOT / "Data" / "validation.csv")
test_df = pd.read_csv(ROOT / "Data" / "test.csv")
if TRAIN_LIMIT is not None:
    assert 0 < TRAIN_LIMIT <= len(train_df)
    train_df = train_df.iloc[:TRAIN_LIMIT]
train_news = train_df.to_dict("records")        # [{"text": ..., "label": ...}, ...]
val_news = val_df.to_dict("records")
test_news = test_df.to_dict("records")
print("Train / validation / test:", len(train_news), len(val_news), len(test_news))
print("Label:", NAMES[train_news[0]["label"]])
print(train_news[0]["text"][:300])

"""## 2. 토크나이저 + 단어 사전 (기본값은 수업 코드와 동일)"""

def clean(text):
    """수정안 A: AG News 잡음 제거 (Data/data_check.py 의 clean()과 동일)"""
    text = re.sub(r"&lt;.*?&gt;", " ", text)        # 이스케이프된 HTML 태그 (주식 시세 링크 등)
    text = re.sub(r"&?#39;", "'", text)              # 작은따옴표
    text = re.sub(r"&quot;|\bquot;", '"', text)      # 큰따옴표
    text = re.sub(r"&?#36;", "$", text)              # 달러
    text = re.sub(r"&amp;|\bamp;", "&", text)        # &
    text = re.sub(r"&?#\d+;", " ", text)             # 나머지 숫자 entity
    text = text.replace("\\", " ")                   # 줄바꿈 자리 / \$ 이스케이프
    return re.sub(r"\s+", " ", text).strip()

PAD, UNK, CLS = "<pad>", "<unk>", "<cls>"
def tokenize(text):
    if CLEAN_TEXT:
        text = clean(text)
    text = re.sub(r"<br\s*/?>", " ", text.lower())
    return re.findall(r"\w+|[^\w\s]", text)

counts = Counter(token for text in train_df["text"] for token in tokenize(text))
specials = [PAD, UNK] + ([CLS] if POOLING == "cls" else [])   # cls pooling만 <cls> 자리를 하나 더 쓴다
itos = specials + [word for word, _ in counts.most_common(VOCAB_LIMIT - len(specials))]
stoi = {word: i for i, word in enumerate(itos)}
PAD_ID, UNK_ID = stoi[PAD], stoi[UNK]
print("Vocabulary size:", len(itos))

def encode(text):
    if POOLING == "cls":                          # 맨 앞에 <cls>를 붙이고 전체 길이는 MAX_LEN 유지
        return [stoi[CLS]] + [stoi.get(token, UNK_ID) for token in tokenize(text)[:MAX_LEN - 1]]
    ids = [stoi.get(token, UNK_ID) for token in tokenize(text)[:MAX_LEN]]
    # An empty text must still have one unmasked token for attention and pooling.
    return ids or [UNK_ID]

def collate_batch(examples):
    encoded = [encode(example["text"]) for example in examples]
    length = max(map(len, encoded))  # pad only to the longest text in this batch
    x = torch.full((len(encoded), length), PAD_ID, dtype=torch.long)
    for i, ids in enumerate(encoded):
        x[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    y = torch.tensor([example["label"] for example in examples], dtype=torch.long)
    return x, y

train_loader = DataLoader(train_news, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch)
val_loader = DataLoader(val_news, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch)
test_loader = DataLoader(test_news, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch)
x_batch, y_batch = next(iter(train_loader))
print("Token ids:", x_batch.shape, "Labels:", y_batch.shape)

"""## 3. 모델 (수업 코드와 동일, 출력만 4클래스. POOLING만 선택)"""

class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, max_len, embed_size, num_heads, num_layers, ff_size, dropout, num_classes):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(max_len, embed_size)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_size, nhead=num_heads, dim_feedforward=ff_size,
            dropout=dropout, batch_first=True,
        )
        # Disable the optional nested-tensor fast path for consistent device behavior.
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        # TransformerEncoder copies the same initial layer; give each copy its own initialization.
        for block in self.encoder.layers:
            for parameter in block.parameters():
                if parameter.dim() > 1:
                    nn.init.xavier_uniform_(parameter)
        self.classifier = nn.Linear(embed_size, num_classes)
        if POOLING == "attn":                        # 토큰마다 점수 1개 → 가중 평균
            self.attn_score = nn.Linear(embed_size, 1)

    def forward(self, tokens):
        padding_mask = tokens.eq(PAD_ID)               # (B, T), True means ignore
        positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
        x = self.token_embedding(tokens) + self.position_embedding(positions)  # (B, T, E)
        x = self.encoder(self.dropout(x), src_key_padding_mask=padding_mask)
        valid = (~padding_mask).unsqueeze(-1)           # (B, T, 1)
        if POOLING == "mean":                           # 수업 코드: 위치별 평균
            pooled = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
        elif POOLING == "max":                          # 차원별 최댓값 (padding 제외)
            pooled = x.masked_fill(~valid, float("-inf")).max(dim=1).values
        elif POOLING == "cls":                          # 맨 앞 <cls> 토큰의 출력
            pooled = x[:, 0]
        else:                                           # attn: softmax(점수)로 가중 평균 (padding 제외)
            score = self.attn_score(x).masked_fill(~valid, float("-inf"))     # (B, T, 1)
            pooled = (torch.softmax(score, dim=1) * x).sum(dim=1)
        return self.classifier(pooled)                  # (B, 4) logits

model = TransformerClassifier(
    len(itos), MAX_LEN, EMBED_SIZE, NUM_HEADS, NUM_LAYERS, FF_SIZE, DROPOUT, NUM_CLASSES
).to(DEVICE)
num_params = sum(p.numel() for p in model.parameters())
print(model)
print("Parameters:", f"{num_params:,}")
print("Logits shape:", model(x_batch.to(DEVICE)).shape)

"""## 4. 학습 + validation (수업 코드와 동일 + epoch 시간 기록 + early stopping)"""

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

def run_epoch(loader, training):
    model.train(training)
    total_loss = total_correct = total_examples = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total_loss += loss.item() * y.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total_examples += y.size(0)
    return total_loss / total_examples, total_correct / total_examples

history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "epoch_time_sec": []}
best_loss = float("inf")
best_state = None
best_epoch = 0
bad_epochs = 0             # validation loss가 연속으로 좋아지지 않은 epoch 수
for epoch in range(1, EPOCHS + 1):
    start = time.time()
    train_loss, train_acc = run_epoch(train_loader, training=True)
    val_loss, val_acc = run_epoch(val_loader, training=False)
    elapsed = time.time() - start
    for key, value in zip(history, (train_loss, val_loss, train_acc, val_acc, elapsed)):
        history[key].append(value)
    if val_loss < best_loss:
        best_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch
        bad_epochs = 0
    else:
        bad_epochs += 1
    print(f"Epoch {epoch:02d}/{EPOCHS} | train loss {train_loss:.4f}, acc {train_acc:.3f} | "
          f"val loss {val_loss:.4f}, acc {val_acc:.3f} | {elapsed:.0f}s", flush=True)
    if bad_epochs >= PATIENCE:
        print(f"Early stopping: validation loss did not improve for {PATIENCE} epochs")
        break
model.load_state_dict(best_state)
print(f"Restored weights from epoch {best_epoch} (lowest validation loss {best_loss:.4f})")

"""## 5. 평가 + 저장"""

test_loss, test_acc = run_epoch(test_loader, training=False)
print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.3f}")

@torch.no_grad()
def predict(loader):
    model.eval()
    labels, preds = [], []
    for x, y in loader:
        preds.append(model(x.to(DEVICE)).argmax(dim=1).cpu())
        labels.append(y)
    return torch.cat(labels).numpy(), torch.cat(preds).numpy()

val_true, val_pred = predict(val_loader)
test_true, test_pred = predict(test_loader)

config = {
    "setting": SETTING,
    "model": f"lab10 TransformerClassifier ({POOLING} pooling)",
    "tokenizer": "lab regex (lowercase, words + punctuation)" + (" + clean()" if CLEAN_TEXT else ""),
    "clean_text": CLEAN_TEXT, "pooling": POOLING,
    "max_len": MAX_LEN, "vocab_limit": VOCAB_LIMIT, "vocab_size": len(itos),
    "embed_size": EMBED_SIZE, "num_heads": NUM_HEADS, "num_layers": NUM_LAYERS, "ff_size": FF_SIZE,
    "dropout": DROPOUT, "optimizer": "AdamW", "learning_rate": LEARNING_RATE, "grad_clip": 1.0,
    "batch_size": BATCH_SIZE, "max_epochs": EPOCHS, "patience": PATIENCE,
    "epochs_run": len(history["train_loss"]), "seed": SEED, "num_threads": torch.get_num_threads(),
    "train_size": len(train_news), "num_params": num_params,
    "best_epoch": best_epoch, "best_val_loss": best_loss,
    "test_loss": test_loss, "total_train_time_sec": sum(history["epoch_time_sec"]),
    "device": str(DEVICE), "torch": torch.__version__,
}
root = Path(tempfile.mkdtemp()) if SMOKE else RESULTS          # SMOKE면 임시 폴더에 저장
save_run(1, SETTING, config, val_true, val_pred, test_true, test_pred, history=history, root=root)
