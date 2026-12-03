# 실험 2 기록: BERT-large 학습 없는 분류 (PET 빈칸 채우기)

- 코드:
  - `Experiment/Code/Experiment_2/score_bert_mlm.py`: BERT 점수 계산 (무거움, 한 번만 실행)
  - `Experiment/Code/Experiment_2/zero_shot.py`: 방법 선택과 채점 (몇 초)
- 그림 코드: `Experiment/Results/Experiment_2/Code/plot_experiment2.py`
- 실행: 2026-12-02 21:30 ~ 12-03 02:26 (데스크톱 CPU, 스레드 6개)
- 일별 경과: `History/2026-12-03.md`

## 1. 목적
- `bert-large-uncased`의 가중치를 **전혀 바꾸지 않고**(학습 없음) AG News를 분류한다.
- 기준은 PET(Schick & Schütze 2020)의 빈칸 채우기 방식이다. 기사를 문장 틀에 넣고 `[MASK]` 자리에 올 단어로 클래스를 정한다.
- PET 원래 설정에서 출발해, validation에서 방법을 한 단계씩 개선한다.

## 2. 방법
### 2-1. 점수 계산 (`score_bert_mlm.py`)
- 문장 틀(pattern) 6개 (`{x}` = 기사 전체):

| 이름 | 틀 | 출처 |
|---|---|---|
| P1 | `[MASK] : {x}` | PET |
| P2 | `[MASK] - {x}` | PET |
| P3 | `{x} ( [MASK] )` | PET |
| P4 | `[MASK] News : {x}` | PET |
| P5 | `[ Category : [MASK] ] {x}` | PET |
| P6 | `{x} This news is about [MASK] .` | 직접 추가 (자연어 문장) |

  - PET는 제목과 본문을 `a`, `b`로 나눠 넣는다. 이 데이터에는 제목/본문 구분이 없어서 기사 전체를 넣었다.
- 후보 단어 32개(클래스당 8개, 모두 BERT 사전에 토큰 하나로 있음):
  - World: world, politics, international, global, government, war, foreign, military
  - Sports: sports, sport, game, games, football, baseball, athletics, soccer
  - Business: business, economy, finance, money, market, economic, financial, company
  - Sci/Tech: tech, technology, science, computer, internet, software, computing, space
- 저장하는 값: 각 기사·패턴에서 `[MASK]` 자리 후보 단어 32개의 log 확률
  - 보정용으로 내용 없는 입력(`"N/A"`, `""`)의 점수도 같이 저장한다.
- 기사 부분은 최대 120 토큰으로 자른다. 패턴의 `[MASK]`는 잘리지 않는다.
- 데이터:
  - validation: 2,000개 (클래스별 500개, 파일 순서대로)
  - test: 7,600개 전부
  - CPU 속도 때문에 validation을 12,000개에서 줄였다.
- 텍스트 두 가지: 원문(raw)과 잡음 정리(clean, `Data/data_check.py`의 `clean()`)
- 계산량: 2 텍스트 × 6 패턴 × 9,600 기사 = 115,200회 (기사당 약 0.2초)
  - 원문 약 3.7시간, clean 약 2.7시간

### 2-2. 방법 선택 (`zero_shot.py`)
- 모든 선택은 validation 2,000개로만 했고, test는 기록만 했다.
- 단계마다 val acc가 **더 좋아질 때만** 바꿨다(greedy).
- 클래스 점수 = 그 클래스 단어들의 **평균 확률**. 단어 수가 달라도 공평하게 비교된다.
- 보정 세 가지:
  - `none`: 보정하지 않음
  - `content_free`: `"N/A"`, `""` 입력의 평균 클래스 확률로 나눔 (Zhao et al. 2021)
  - `val_prior`: validation 기사 전체의 평균 예측으로 나눔 (라벨은 쓰지 않음)

## 3. 결과
### 3-1. 단계별 선택 (`Data/dev_steps.csv`, `Data/summary.csv`)
| 단계 | 비교한 선택지 (val acc %) | 고른 것 | val acc | test acc | test macro F1 |
|---|---|---|---:|---:|---:|
| 1. 패턴 (PET 단어, 원문, 보정 없음) | P1 56.20 / P2 51.45 / P3 39.45 / P4 44.75 / P5 49.35 / P6 26.95 | P1 | 56.20 | 56.28 | 52.50 |
| 2. verbalizer | 1단어(PET) 56.20 / 4단어 69.35 / 8단어 73.90 | 8단어 (`all8`) | 73.90 | 74.96 | 74.18 |
| 3. 보정 | 없음 73.90 / content-free 79.15 / validation 평균 77.60 | content-free (최고 패턴이 P6으로 바뀜) | 79.15 | 78.87 | 78.72 |
| 4. 텍스트 | 원문 79.15 / clean 78.95 | 원문 | 79.15 | 78.87 | 78.72 |
| 5. 패턴 앙상블 | 1개 79.15 / 상위 3개 80.35 / 6개 전부 77.70 | **상위 3개 (P6+P5+P4)** | **80.35** | **80.91** | **80.86** |

- 단계 2~4에서는 선택지마다 가장 좋은 패턴을 다시 골라 비교했다.
- 무작위로 고르면 25%다.

### 3-2. 전체 조합 (원문, 패턴 1개, val acc %) (`Data/dev_grid_val.csv`)
| 보정 | 패턴 | PET 1단어 | 4단어 | 8단어 |
|---|---|---:|---:|---:|
| 없음 | P1 | 56.20 | 69.35 | 73.90 |
| | P2 | 51.45 | 61.95 | 70.50 |
| | P3 | 39.45 | 55.65 | 58.90 |
| | P4 | 44.75 | 53.35 | 58.05 |
| | P5 | 49.35 | 69.15 | 70.70 |
| | P6 | 26.95 | 56.60 | 56.30 |
| content-free | P1 | 45.50 | 61.35 | 63.90 |
| | P2 | 45.30 | 64.40 | 69.45 |
| | P3 | 38.20 | 42.00 | 45.95 |
| | P4 | 69.15 | 72.85 | 72.40 |
| | P5 | 50.40 | 73.05 | 74.45 |
| | P6 | 57.05 | 73.90 | **79.15** |
| validation 평균 | P1 | 60.40 | 76.40 | 77.60 |
| | P2 | 55.40 | 71.45 | 73.65 |
| | P3 | 46.10 | 62.30 | 60.80 |
| | P4 | 66.95 | 72.90 | 74.95 |
| | P5 | 53.05 | 75.25 | 76.80 |
| | P6 | 56.90 | 73.40 | 76.60 |

### 3-3. 최종 방법의 test 결과
- 최종 방법: 원문 + 클래스당 8단어 + content-free 보정 + P6, P5, P4 평균
- test acc **80.91%**, macro F1 **0.8086**
- 클래스별 F1: World 0.810 / Sports 0.896 / Business 0.761 / Sci/Tech 0.768

| 정답 \ 예측 | World | Sports | Business | Sci/Tech | recall |
|---|---:|---:|---:|---:|---:|
| World | **1746** | 52 | 77 | 25 | 91.9% |
| Sports | 158 | **1651** | 84 | 7 | 86.9% |
| Business | 274 | 14 | **1444** | 168 | 76.0% |
| Sci/Tech | 233 | 67 | 292 | **1308** | 68.8% |

## 4. 해석
- **PET 원래 설정(P1, 단어 1개)은 56%다.** 무작위(25%)보다는 훨씬 높지만 약하다.
- **verbalizer를 넓힌 효과가 가장 컸다 (+17.7%p).**
  - 단어 하나(예: "tech")는 BERT가 그 자리에 잘 쓰지 않는 단어일 수 있다.
  - 여러 단어의 확률을 평균하면 단어 하나에 따른 편차가 줄어든다.
  - 거의 모든 패턴·보정 조합에서 1단어 < 4단어 ≤ 8단어 순서다.
- **보정이 두 번째로 컸다 (+5.3%p).** BERT는 패턴마다 특정 단어를 원래부터 선호한다.
  - 예: P6은 보정 없이 PET 단어를 쓰면 26.95%로, 거의 한 클래스만 고른다.
  - content-free 점수로 나누면 79.15%가 되어 단일 패턴 중 최고가 된다.
  - 보정이 모든 패턴에 이득은 아니다. P1은 content-free 보정 후 오히려 내려갔다(73.90 → 63.90).
  - 그래서 보정을 바꿀 때 패턴도 다시 골랐다.
- **잡음 정리(clean)는 도움이 안 됐다 (−0.2%p).** 실험 1의 `clean`과 같은 방향이다.
- **패턴 앙상블:**
  - 상위 3개 평균은 +1.2%p였다.
  - 6개 전부 평균은 오히려 77.70%로 내려갔다. 약한 패턴(P3 45.95% 등)이 섞이면 손해다.
- **남은 오류는 World 쪽으로 쏠린다.**
  - World로 잘못 예측한 기사: 665건 (Sports 158 + Business 274 + Sci/Tech 233)
  - 그 결과 World recall은 92%로 높지만, Sci/Tech recall은 69%다.
  - "world", "global", "international" 같은 단어가 경제·기술 기사의 `[MASK]` 자리에도 잘 어울리기 때문으로 보인다.
  - 학습한 모델(실험 1, 3)의 오류는 주로 Business ↔ Sci/Tech 사이에 있었다. 이 실험과는 패턴이 다르다.
- **validation 2,000개로 고른 방법이 test에서도 유지됐다.** 단계마다 val과 test의 차이가 ±1.1%p 이내다.
- **한계:**
  - 후보 단어 32개와 P6은 직접 정했다. 클래스 이름을 아는 사람의 사전 지식이 들어가 있다.
  - validation 정확도로 고르는 과정 자체가 라벨 2,000개를 쓰는 셈이다. 엄밀한 zero-shot은 아니고 "학습 없음(가중치 고정)"이다.

## 5. 파일
- `Data/scores/{raw|clean}_{validation|test}.npz`: BERT 점수
  - `logp` (6, 기사 수, 32), `cf_logp` (6, 2, 32), `labels`, `words`, `patterns`
  - 이 파일만 있으면 BERT 없이 `zero_shot.py`를 다시 돌릴 수 있다.
- `Data/dev_grid_val.csv`: 2 텍스트 × 3 verbalizer × 3 보정 × 6 패턴 = 108개 조합의 val acc와 macro F1
- `Data/dev_steps.csv`: 단계별 선택지와 선택 결과
- `Data/step{1..5}_*/`: 단계별 최종 선택의 `config.json`, `metrics_*.csv`, `confusion_*.csv`
- `Data/summary.csv`: 단계별 val/test 점수
- `Data/logs/score_bert_mlm.log`: 점수 계산 로그 (패턴별 소요 시간)
- `Figure/`:
  - `exp2_steps.png`: 단계별 val/test acc
  - `exp2_grid.png`: 패턴 × verbalizer × 보정 표
  - `exp2_confusion.png`: 최종 test confusion matrix
