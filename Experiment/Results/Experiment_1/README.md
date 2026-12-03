# 실험 1 기록: 수업 Transformer + 수정안 ablation

- 코드: `Experiment/Code/Experiment_1/train_transformer.py`, `run_all.sh`
- 그림 코드: `Experiment/Results/Experiment_1/Code/plot_experiment1.py`
- 실행 기간: 2026-12-02 11:03 ~ 12-03 01:13 (데스크톱)
- 일별 경과: `History/2026-12-02.md`, `History/2026-12-03.md`

## 1. 목적
- 수업 lab10 Transformer(IMDb 감성 분류용)를 AG News 4클래스 분류에 맞춰 baseline으로 학습한다.
- baseline에서 **한 가지씩만** 바꾼 수정안을 학습해, 각 수정이 성능에 주는 효과를 확인한다(ablation).

## 2. 공통 조건
| 항목 | 값 |
|---|---|
| 모델 | lab10 TransformerClassifier: embedding 128, head 4, layer 2, FF 256, dropout 0.1 |
| 입력 | 수업 정규식 토크나이저(소문자, 단어 + 구두점), 최대 128 토큰 |
| 사전 | train에서 빈도순 상위 20,000개 (PAD, UNK 포함) |
| 학습 | AdamW lr 3e-4, batch 32, grad clip 1.0 |
| 종료 | 최대 15 epoch. val loss가 2 epoch 연속 좋아지지 않으면 멈추고, val loss가 가장 낮았던 epoch의 가중치로 되돌린다. |
| 데이터 | train 108,000 / validation 12,000 / test 7,600 (모든 실험 공통 split) |
| 장치 | CPU (i7-10700), 설정당 스레드 2개(`NUM_THREADS=2`), 4개 설정을 동시에 실행 |
| 환경 | Python 3.14.4, torch 2.14.1+cpu |
| seed | 42 (seed 실험만 1, 2) |

- 수업 코드와 다른 점은 두 가지다. 출력을 4클래스로 바꿨고, 고정 5 epoch 대신 early stopping을 썼다.
- `lab_5epoch`는 수업 설정 그대로(5 epoch 고정) 돌린 참고 기록이다(val 90.98 / test 90.89).
  - 아직 덜 학습된 상태라 비교 기준으로 쓰지 않는다.

## 3. 설정 목록
| 설정 | 바꾼 것 (환경변수) | 그룹 |
|---|---|---|
| `baseline` | 없음 | 기준 |
| `baseline_seed1`, `baseline_seed2` | `SEED=1`, `SEED=2` | seed 잡음 측정 |
| `clean` | `CLEAN_TEXT=1`: HTML 태그, `&quot;`, `#39;` 같은 잡음 정리 (`Data/data_check.py`의 `clean()`) | A. 텍스트 정리 |
| `vocab_10k`, `vocab_30k`, `vocab_50k` | `VOCAB_LIMIT` = 10,000 / 30,000 / 50,000 | B. 사전 크기 |
| `pool_max` | `POOLING=max`: padding을 뺀 토큰 중 차원별 최댓값 | C. pooling |
| `pool_cls` | `POOLING=cls`: 맨 앞에 `[CLS]` 토큰을 붙이고 그 위치의 출력을 사용 | C. pooling |
| `pool_attn` | `POOLING=attn`: 토큰마다 점수(Linear 128→1)를 계산해 softmax 가중합. 파라미터 129개 추가 | C. pooling |
| `pool_attn_vocab50k` | `POOLING=attn VOCAB_LIMIT=50000` | D. 조합 |

- 실행 방법(Assignment 4 폴더에서):
  - 전체 실행: `bash Experiment/Code/Experiment_1/run_all.sh`
  - 일부만 실행: `bash Experiment/Code/Experiment_1/run_all.sh pool_attn_vocab50k`
- 실행 순서:
  - 1차(12/2 11:03 ~ 18:43): 조합을 뺀 10개 설정을 4개씩 동시에 돌렸다.
  - 2차(12/2 21:35 ~ 12/3 01:13): 조합 1개를 돌렸다. 실험 2의 BERT 점수 계산(스레드 6개)과 동시에 실행했다.
- 비교 기준: seed 42 baseline은 seed 3개 중 점수가 가장 높았다. 그래서 seed 3개의 **평균**을 기준으로 삼는다.
  - 3-seed 평균: val 91.47 / test 91.37
- 판정 규칙: val과 test가 **둘 다** seed 범위 밖일 때만 효과가 있다고 본다.
  - seed 범위: val 91.40~91.53, test 90.93~91.71
- 최종 선택 규칙: **validation 정확도**로 고른다. test는 쓰지 않는다.
  - val 1위와의 차이가 seed끼리의 val 차이보다 작으면 같은 성능으로 본다. 그때는 파라미터가 적은(단순한) 설정을 고른다.
  - seed끼리의 val 차이: 최대 16건 (validation 12,000개 중, 0.133%p)
  - 실험 3도 같은 원칙을 쓴다 (동률이면 단순한 쪽).

## 4. 결과
| 설정 | epoch (최적/실행) | 파라미터 | val acc | test acc | test macro F1 | Δval / Δtest (3-seed 평균 대비) | 판정 |
|---|---|---:|---:|---:|---:|---|---|
| `baseline` (seed 42) | 7 / 9 | 2.84M | 91.53 | 91.71 | 91.69 | (기준) | |
| `baseline_seed1` | 5 / 7 | 2.84M | 91.40 | 90.93 | 90.91 | (기준) | |
| `baseline_seed2` | 7 / 9 | 2.84M | 91.47 | 91.47 | 91.49 | (기준) | |
| **3-seed 평균** | | | **91.47** | **91.37** | 91.36 | | |
| `clean` | 8 / 10 | 2.84M | 91.33 | 91.26 | 91.24 | −0.13 / −0.11 | 효과 없음 (val은 seed 범위보다 낮음) |
| `vocab_10k` | 9 / 11 | 1.56M | 91.67 | 91.51 | 91.49 | +0.20 / +0.14 | test는 seed 범위 안 |
| `vocab_30k` | 7 / 9 | 4.12M | 91.59 | 91.63 | 91.61 | +0.13 / +0.26 | seed 범위 안 |
| **`vocab_50k`** | 9 / 11 | 6.68M | **92.03** | **92.00** | 91.98 | **+0.56 / +0.63** | **효과 있음** |
| `pool_max` | 7 / 9 | 2.84M | 91.74 | 91.63 | 91.61 | +0.28 / +0.26 | test는 seed 범위 안 |
| `pool_cls` | 7 / 9 | 2.84M | 91.55 | 91.87 | 91.85 | +0.08 / +0.49 | val은 seed 범위 안 |
| **`pool_attn`** | 8 / 10 | 2.84M | **91.90** | **92.08** | **92.06** | **+0.43 / +0.71** | **효과 있음** |
| `pool_attn_vocab50k` | 7 / 9 | 6.68M | 91.60 | 91.68 | 91.67 | +0.13 / +0.31 | 효과가 더해지지 않음 |
| (참고) `lab_5epoch` | 5 / 5 | 2.84M | 90.98 | 90.89 | 90.85 | | 비교 대상 아님 |

클래스별 test F1 (%):

| 설정 | World | Sports | Business | Sci/Tech |
|---|---:|---:|---:|---:|
| baseline seed 3개 (범위) | 91.36~92.43 | 95.97~96.84 | 87.65~88.25 | 88.67~89.26 |
| `clean` | 92.19 | 96.40 | 87.79 | 88.58 |
| `vocab_10k` | 92.27 | 96.92 | 88.20 | 88.59 |
| `vocab_30k` | 92.39 | 96.79 | 87.96 | 89.28 |
| `vocab_50k` | 92.56 | 96.98 | 88.67 | 89.69 |
| `pool_max` | 92.33 | 96.66 | 88.36 | 89.09 |
| `pool_cls` | 92.41 | 96.46 | 88.78 | 89.75 |
| `pool_attn` | 92.30 | 96.78 | 89.08 | 90.07 |
| `pool_attn_vocab50k` | 92.12 | 96.82 | 88.35 | 89.39 |

- 학습 시간: 설정당 1.6~4.2시간.
  - 동시에 도는 작업 수가 달라 시간끼리는 비교할 수 없다. 1차 초반에는 4개, 후반에는 2~3개가 동시에 돌았다.
  - 시간과 epoch별 기록: 각 설정 폴더의 `config.json`(`total_train_time_sec`)과 `history.csv`

## 5. 해석
- **효과가 확인된 수정안은 `pool_attn`과 `vocab_50k` 두 개다.** 둘 다 val과 test가 모두 seed 범위 밖이다.
  - 오른 부분은 주로 서로 헷갈리기 쉬운 **Business와 Sci/Tech의 F1**이다(+0.8~1.0%p).
  - World와 Sports는 원래 높아서 변화가 거의 없다.
  - `pool_attn`: mean pooling은 모든 토큰을 같은 비중으로 섞는다. attention pooling은 회사명이나 기술 용어처럼 클래스를 가르는 단어에 가중치를 더 줄 수 있다. 파라미터는 129개만 늘었다.
  - `vocab_50k`: 사전 2만 개에서는 회사명, 제품명 같은 고유명사가 UNK가 된다. 사전을 늘리면 이 단어들이 살아난다. 대신 파라미터가 2.4배로 늘고 학습도 가장 오래 걸렸다.
- **사전 크기와 성능은 단조롭지 않다**(10k ≈ 20k ≈ 30k < 50k). 30k까지는 seed 잡음 수준이다.
- **잡음 정리(`clean`)는 효과가 없었다**(오히려 −0.1%p).
  - 정리된 `#39;`, `&lt;b&gt;` 같은 조각은 출처나 형식에 대한 단서일 수 있다.
  - 수업 토크나이저가 이미 구두점을 분리하므로, 정리해서 얻는 이득도 작다.
- **조합(`pool_attn + vocab_50k`)은 두 단독 수정안보다 낮았다.** 가능한 이유는 두 가지다.
  - 단독 수정안의 효과(+0.6~0.7%p) 중 일부가 seed 운이었을 수 있다. 수정안은 seed 1개씩만 돌렸다.
  - 사전이 커지면 드물게 나오는 단어 임베딩이 늘어난다. attention이 이런 단어에 가중치를 주면 과적합 쪽으로 갈 수 있다.
  - 이번 실험만으로는 둘을 구별할 수 없다.
- **seed 잡음이 수정안 효과와 비슷한 크기다.** seed만 바꿔도 test가 0.8%p 차이 난다. 결론은 이 한계 안에서만 유효하다.
- **최종 설정 (3절의 선택 규칙): `pool_attn`**
  - val 1위는 `vocab_50k`(92.03%)이고, `pool_attn`(91.90%)과의 차이는 15건(0.125%p)이다.
  - seed만 바꿔도 val이 16건(0.133%p)까지 차이 나므로, 둘은 같은 성능으로 본다.
  - 그래서 파라미터가 적은 `pool_attn`을 고른다 (2.84M, baseline + 129개. `vocab_50k`는 6.68M).
  - `pool_attn`의 test: acc 92.08%, macro F1 92.06%

## 6. 파일
- `Data/{설정}/`:
  - `config.json`: 하이퍼파라미터, 최적 epoch, 학습 시간
  - `history.csv`: epoch별 loss와 acc
  - `metrics_{val,test}.csv`, `confusion_{val,test}.csv`
- `Data/summary.csv`: 설정별 val/test acc, macro F1, 클래스별 F1
- `Data/logs/`: 설정별 학습 로그, `run_all.log`(1차 실행), `run_all_combo.log`(조합)
- `Figure/`:
  - `{설정}_curve.png`: 학습 곡선
  - `{설정}_confusion.png`: test confusion matrix
  - `comparison_accuracy.png`: val/test accuracy, seed 범위(회색 띠), 3-seed 평균과의 차이
  - `comparison_f1_delta.png`: 클래스별 F1 변화량 (3-seed 평균 대비)
