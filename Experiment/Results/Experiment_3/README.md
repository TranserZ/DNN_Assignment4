# 실험 3 기록: BERT-base fine-tuning (pooling, 분류 head)

- 코드: `Experiment/Code/Experiment_3/bert_finetune.ipynb` (Colab, 출력 포함 커밋)
- 그림 코드: `Experiment/Results/Experiment_3/Code/plot_experiment3.py`
- 실행: 2026-12-02 Google Colab (Tesla T4)
- 일별 경과: `History/2026-12-02.md`

## 1. 목적
- `bert-base-uncased`를 AG News 4클래스로 fine-tuning한다.
- 문장 표현을 만드는 방법(pooling)과 분류 head 구조를 바꿔 각각의 효과를 본다.

## 2. 공통 조건
| 항목 | 값 |
|---|---|
| 모델 | `google-bert/bert-base-uncased` (전체 가중치 학습) |
| 입력 | BERT WordPiece, 최대 128 토큰, 원문 |
| 학습 | AdamW lr 2e-5, weight decay 0.01, batch 32, grad clip 1.0 |
| 스케줄 | linear warmup 6% + linear decay |
| epoch | 2 (고정). val loss가 가장 낮은 epoch의 가중치로 평가 |
| 정밀도 | fp16 AMP |
| seed | 42 |
| 데이터 | train 108,000 / validation 12,000 / test 7,600 |
| 환경 | Colab T4, torch 2.14.1+cu130, transformers 5.22.1 |

- 데이터 확인: Colab에서 HuggingFace 데이터로 split을 로컬과 같은 방법으로 다시 만들었다.
  - 방법: train의 10%를 stratified로, seed 42로 validation 분리
  - fingerprint를 비교해 로컬 `Data/`와 같은 split임을 확인했다.
- 노트북이 결과를 zip으로 내려받는다. 그 zip을 `Experiment/Results/`에서 풀면 `Experiment_3/Data/`가 생긴다.

## 3. 설정
| 설정 | 문장 표현 (pooling) | 분류 head | 확인하려는 것 | 파라미터 |
|---|---|---|---|---:|
| `cls_linear` (baseline) | `[CLS]` 토큰 벡터 | Linear 768→4 | 기준 (BERT 논문 방식) | 108.89M |
| `mean_linear` | padding을 뺀 모든 토큰의 평균 | Linear 768→4 | pooling 방식의 효과 | 108.89M |
| `cls_mlp` | `[CLS]` 토큰 벡터 | 2층 MLP 768→256→4 | head 모듈 추가의 효과 | 109.09M |

## 4. 결과
| 설정 | val acc | test acc | test macro F1 | val loss (최적) | test loss | 학습 시간 |
|---|---:|---:|---:|---:|---:|---:|
| `cls_linear` | **94.63** | **94.58** | **94.58** | 0.1704 | 0.1754 | 23분 |
| `mean_linear` | 94.58 | 94.55 | 94.56 | **0.1673** | **0.1714** | 23분 |
| `cls_mlp` | **94.63** | 94.43 | 94.44 | 0.1711 | 0.1783 | 23분 |

epoch별 기록 (`history.csv`):

| 설정 | epoch | train loss | train acc | val loss | val acc |
|---|---:|---:|---:|---:|---:|
| `cls_linear` | 1 | 0.2446 | 91.29 | 0.1711 | 94.37 |
| | 2 | 0.1233 | 95.92 | 0.1704 | 94.63 |
| `mean_linear` | 1 | 0.2469 | 91.28 | 0.1767 | 94.07 |
| | 2 | 0.1239 | 95.91 | 0.1673 | 94.58 |
| `cls_mlp` | 1 | 0.2610 | 91.33 | 0.1780 | 93.88 |
| | 2 | 0.1296 | 95.87 | 0.1711 | 94.63 |

클래스별 test F1 (%):

| 설정 | World | Sports | Business | Sci/Tech |
|---|---:|---:|---:|---:|
| `cls_linear` | 95.88 | 98.74 | 91.60 | 92.12 |
| `mean_linear` | 95.84 | 98.76 | 91.60 | 92.02 |
| `cls_mlp` | 95.62 | 98.74 | 91.46 | 91.93 |

## 5. 해석
- **세 설정의 차이는 0.15%p 이내로 매우 작다.**
  - 실험 1의 seed 잡음(test 최대 0.8%p)과 비교하면 의미 있는 차이로 볼 수 없다.
  - 사전학습된 BERT의 표현이 이미 강력하다. 그래서 pooling 방식이나 head 구조는 결과를 거의 바꾸지 못했다.
- `mean_linear`의 val/test loss가 가장 낮다. 확률 보정 면에서는 약간 낫지만, 정확도 차이는 없다.
- `cls_mlp`는 파라미터가 20만 개 늘었지만 이득이 없다. 1 epoch에서는 오히려 가장 낮았다(93.88).
- **epoch 수 (2로 고정)**
  - 세 설정 모두 val loss가 가장 낮은 epoch이 마지막(epoch 2)이었다. 즉 val loss와 val acc는 아직 조금씩 좋아지고 있었다.
  - 다만 좋아진 폭은 작다.
    - val loss: `cls_linear` 0.171 → 0.170, `cls_mlp` 0.178 → 0.171, `mean_linear` 0.177 → 0.167
    - 같은 기간 train loss는 절반으로 줄었다(0.24~0.26 → 0.12~0.13). train과 val의 차이가 벌어지기 시작했다.
  - epoch을 늘리면 더 좋아질지, 과적합될지는 이번 실험으로 알 수 없다 (3 epoch 이상은 돌리지 않았다).
- **최종 설정 (validation 기준):** `cls_linear`와 `cls_mlp`가 val 94.63%로 같다. 더 단순한 `cls_linear`를 고른다.
  - test 94.58%, macro F1 94.58%
- 실험 1 최종(`pool_attn`, test 92.08%)보다 +2.5%p 높다.
  - 남은 오류는 실험 1과 같이 주로 Business ↔ Sci/Tech 사이다.
- **한계:** seed 1개, epoch 2로 고정했다. 차이가 작아 seed를 더 돌려야 결론을 낼 수 있다.

## 6. 파일
- `Data/{설정}/`: `config.json`, `history.csv`, `metrics_{val,test}.csv`, `confusion_{val,test}.csv`
- `Data/summary.csv`
- `Figure/`:
  - `{설정}_curve.png`: 학습 곡선
  - `{설정}_confusion.png`: test confusion matrix
