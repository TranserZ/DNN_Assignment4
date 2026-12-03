# Assignment 4: News Topic Classification (AG News)

AG News 기사를 4개 주제(World / Sports / Business / Sci/Tech)로 분류하는 과제.
과제 내용은 [Docs/Information/Assignment_Explanation.md](Docs/Information/Assignment_Explanation.md)에 정리되어 있다.

## 디렉토리 구조

```
Assignment 4/
├── Docs/
│   ├── Information/
│   │   ├── Assignment 4 _ News topic classification.pdf
│   │   └── Assignment_Explanation.md
│   ├── Backup/
│   │   └── transformer.py
│   └── Report/
│       ├── Assignment4_Report.md  (보고서 본문 초안, 영어)
│       └── Report.md       (보고서 뼈대, 영어, 상세판)
├── Data/
│   ├── train.csv / validation.csv / test.csv
│   ├── data_check.py
│   ├── plot_data_check.py
│   ├── DataAnalysis.md
│   └── Analysis/           (data_check.py 결과: class_counts.csv, lengths.csv, summary.json 등)
│       └── Figure/         (data_*.png)
├── Experiment/
│   ├── Code/
│   │   ├── evaluate.py
│   │   ├── Experiment_1/
│   │   │   ├── train_transformer.py
│   │   │   └── run_all.sh
│   │   ├── Experiment_2/
│   │   │   ├── score_bert_mlm.py      (BERT-large [MASK] 점수 계산, 무거움)
│   │   │   └── zero_shot.py           (점수로 방법 개발, 가벼움)
│   │   └── Experiment_3/
│   │       └── bert_finetune.ipynb    (Colab GPU용)
│   └── Results/
│       ├── Experiment_1/
│       │   ├── README.md   (실험 기록: 조건, 설정, 전체 결과표, 해석)
│       │   ├── Data/       (summary.csv, {설정 이름}/ 폴더, logs/{설정 이름}.log)
│       │   ├── Figure/     ({설정 이름}_curve.png, {설정 이름}_confusion.png, comparison_*.png)
│       │   └── Code/
│       │       └── plot_experiment1.py
│       ├── Experiment_2/
│       │   ├── README.md   (실험 기록)
│       │   ├── Data/       (scores/*.npz, dev_grid_val.csv, dev_steps.csv, step{N}_*/, summary.csv)
│       │   ├── Figure/     (exp2_steps.png, exp2_grid.png, exp2_confusion.png)
│       │   └── Code/
│       │       └── plot_experiment2.py
│       └── Experiment_3/
│           ├── README.md   (실험 기록)
│           ├── Data/       (summary.csv, cls_linear/, mean_linear/, cls_mlp/. Colab 결과 zip을 Experiment/Results/ 에서 풀면 생김)
│           ├── Figure/     ({설정 이름}_curve.png, {설정 이름}_confusion.png)
│           └── Code/
│               └── plot_experiment3.py
├── History/
├── Submission/
├── requirements.txt
├── .gitignore
└── README.md
```

## 각 폴더 / 파일의 목적

| 경로 | 목적 |
|---|---|
| `Docs/Information/` | 과제 자료 모음. 직접 수정하지 않는다. |
| `Docs/Information/Assignment 4 _ News topic classification.pdf` | 과제 원본 설명 |
| `Docs/Information/Assignment_Explanation.md` | 과제 PDF를 핵심만, 이해하기 쉽게 정리한 문서 |
| `Docs/Backup/` | 원본 코드 백업. 직접 수정하지 않는다. |
| `Docs/Report/Assignment4_Report.md` | 보고서 본문 초안 (영어, Word 5~8쪽 목표). 사용자가 준 목차를 따랐다. 그림·코드 자리는 `[Figure N: 경로]` + 캡션으로 표시해 Word에서 직접 넣는다. |
| `Docs/Report/Report.md` | 보고서 뼈대 (영어, Assignment 1 보고서 형식). 표의 숫자는 결과 csv에서 채웠고, `> ✏️` 블록은 쓸 내용 메모다. 그림은 이 파일 기준 상대 경로로 연결했다. |
| `Docs/Backup/transformer.py` | 수업 lab10(week13) 코드 원본. IMDb 감성 분류용 Transformer이며, 실험 1의 출발점이다. |
| `Data/` | AG News 데이터. train / validation / test csv (컬럼 `text`, `label`). 모든 실험이 이 split을 공유한다. validation은 원본 train의 10%를 클래스 비율 유지(stratified), seed 42로 분리했다. |
| `Data/DataAnalysis.md` | 데이터 심층 분석 결과 (길이, 잡음, 출처 태그, 단어 사전, 클래스 간 유사도, 중복 등)와 실험에 반영할 결정 사항 |
| `Experiment/Code/evaluate.py` | 1단계. 실험 1~3 공통 채점·저장 함수. `evaluate()`는 클래스별 P/R/F1, accuracy, macro/weighted 평균, confusion matrix를 계산하고, `save_run()`은 설정 1개의 결과를 아래 형식으로 저장한다. |
| `Data/data_check.py` | 0단계. 데이터 다운로드 → 분할 → `Data/`에 저장, 분석 수치를 `Data/Analysis/`에 저장 |
| `Data/plot_data_check.py` | 0단계 분석 그래프 (`Data/Analysis/Figure/data_*.png`) 생성 |
| `Data/Analysis/` | 0단계 분석 수치(csv, json)와 그림(`Figure/`) |
| `Experiment/Code/Experiment_1/train_transformer.py` | 실험 1. 수업 Transformer를 AG News 4클래스로 학습한다. 학습은 최대 15 epoch + early stopping(patience 2)이다. 수정안은 환경변수로 고른다: `SETTING`(결과 폴더 이름), `CLEAN_TEXT`(잡음 정리), `VOCAB_LIMIT`(사전 크기), `POOLING`(mean/max/cls/attn), `SEED`, `NUM_THREADS`. 기본값은 모두 baseline(= 수업 코드)과 같다. `SMOKE=1`을 붙이면 train 2,000개, 1 epoch로 동작만 확인하고 결과는 임시 폴더에 저장한다. |
| `Experiment/Code/Experiment_1/run_all.sh` | 실험 1의 모든 설정(baseline, 수정안 7개, seed만 바꾼 baseline 2개, 조합 1개)을 같은 조건(CPU 스레드 2개)으로 4개씩 동시에 돌린다. 로그는 `Results/Experiment_1/Data/logs/`. |
| `Experiment/Results/Experiment_1/Data/lab_5epoch/` | 참고 기록. 수업 설정 그대로(5 epoch 고정)의 결과이며 test acc는 90.89%다. 덜 학습된 상태라 비교 기준(baseline)으로는 쓰지 않는다. |
| `Experiment/Code/Experiment_2/score_bert_mlm.py` | 실험 2-1. `bert-large-uncased`(학습 없음)에 6개 문장 틀(pattern)을 넣고, `[MASK]` 자리에 후보 단어 32개가 올 log 확률을 원문/clean, validation 2,000개/test 7,600개에 대해 저장한다 (`Results/Experiment_2/Data/scores/`). CPU에서 기사당 약 0.22초가 걸려 전체 약 7시간이다. `SPEED=1`을 붙이면 속도만 잰다. |
| `Experiment/Code/Experiment_2/zero_shot.py` | 실험 2-2. 저장된 점수로 패턴 → verbalizer → 보정 → 텍스트 → 패턴 앙상블 순서로 validation에서 greedy하게 고르고, 단계별 val/test 점수를 저장한다. 몇 초면 끝난다. |
| `Experiment/Results/Experiment_2/Code/plot_experiment2.py` | 실험 2 그림 (단계별 정확도, 조합 표, 최종 confusion matrix) |
| `Experiment/Code/Experiment_3/bert_finetune.ipynb` | 실험 3 Colab 노트북. `bert-base-uncased` fine-tuning 3설정(`cls_linear` baseline, `mean_linear`, `cls_mlp`)을 2 epoch씩 학습하고, 결과 zip을 다운로드한다. split은 HuggingFace에서 다시 만들고 fingerprint로 로컬과 같은지 확인한다. |
| `Experiment/Results/Experiment_3/Code/plot_experiment3.py` | 실험 3 그림 (plot_experiment1.py와 같은 코드) |
| `requirements.txt` | 사용한 패키지 버전 |
| `Experiment/Results/Experiment_1/Code/plot_experiment1.py` | 실험 1 그림. 설정별 학습 곡선(`{설정}_curve.png`)과 test confusion matrix(`{설정}_confusion.png`), 설정 비교(`comparison_accuracy.png`: val/test accuracy와 seed 잡음 폭, `comparison_f1_delta.png`: 클래스별 F1 변화량)를 그린다. |
| `Experiment/Code/Experiment_N/` | 실험 N의 코드. 여러 설정값(하이퍼파라미터, 구조 등)을 테스트하는 코드를 저장한다. |
| `Experiment/Results/Experiment_N/README.md` | 실험 N의 상세 기록: 목적, 공통 조건, 설정 목록, 전체 결과표, 해석, 파일 설명. 보고서는 이 문서를 바탕으로 쓴다. |
| `Experiment/Results/Experiment_N/Data/` | 실험 N의 결과 데이터 (학습 로그, 지표 수치 등) |
| `Experiment/Results/Experiment_N/Figure/` | 실험 N의 그림, 그래프, 표 |
| `Experiment/Results/Experiment_N/Code/` | `Data/`의 결과로 `Figure/`를 만드는 코드 |
| `History/` | 날짜별 시행착오 기록. 파일 이름은 `YYYY-MM-DD.md` |
| `Submission/` | 최종 제출 파일 모음 (노트북, 코드, 제출용 README). 보고서는 넣지 않는다. |
| `README.md` | 이 문서. 디렉토리 구조와 각 파일의 설명 |

## 실험 결과 저장 형식 (`save_run()`)
설정 1개를 돌릴 때마다 아래 파일이 생긴다.

```
Experiment/Results/Experiment_N/Data/
├── summary.csv            ← 모든 설정을 한 줄씩 모은 비교표 (val/test accuracy, macro F1, 클래스별 test F1)
└── {설정 이름}/
    ├── config.json        ← 하이퍼파라미터
    ├── history.csv        ← epoch별 train/val loss, acc (학습하는 실험만)
    ├── metrics_val.csv    ← 클래스별 P/R/F1 + macro/weighted 평균 + accuracy (validation)
    ├── metrics_test.csv   ← 같은 내용 (test)
    ├── confusion_val.csv  ← 4x4 confusion matrix (행 = 정답, 열 = 예측)
    └── confusion_test.csv
```

- 설정은 **validation 점수로 고르고**, 보고서에는 test 점수를 쓴다.
- 같은 설정 이름으로 다시 저장하면 이전 결과를 덮어쓰고, `summary.csv`의 해당 줄도 교체된다.
- 그림(학습 곡선, confusion matrix)은 `Experiment/Results/Experiment_N/Code/`의 스크립트가 이 csv로 그린다.

## 실험 구성

| 실험 | 내용 | 모델 |
|---|---|---|
| Experiment_1 | 수업 Transformer를 baseline으로 두고, 수정안 2개 이상을 ablation으로 비교 | lab10 Transformer |
| Experiment_2 | 학습 없이 빈칸 채우기(PET) 방식으로 분류 | `bert-large-uncased` |
| Experiment_3 | BERT fine-tuning (pooling, 추가 모듈 설계) | `bert-base-uncased` |

### 결과 요약 (상세: `Experiment/Results/Experiment_N/README.md`)

| 실험 | 설정 (validation으로 선택) | val acc | test acc | test macro F1 |
|---|---|---:|---:|---:|
| 1 | baseline (seed 3개 평균) | 91.47 | 91.37 | 91.36 |
| 1 | **`pool_attn`** (attention pooling) **← 최종** | 91.90 | 92.08 | 92.06 |
| 1 | `vocab_50k` (사전 5만, val 1위) | 92.03 | 92.00 | 91.98 |
| 2 | 원문 + 8단어 verbalizer + content-free 보정 + 패턴 3개 앙상블 (학습 없음) | 80.35 | 80.91 | 80.86 |
| 3 | `cls_linear` | 94.63 | 94.58 | 94.58 |

- 실험 1 최종이 `pool_attn`인 이유:
  - val 1위 `vocab_50k`와의 차이는 15건(12,000개 중)이고, seed만 바꿔도 16건 차이가 난다. 그래서 둘을 같은 성능으로 본다.
  - 같은 성능이면 파라미터가 적은 쪽을 고른다 (2.84M vs 6.68M). 실험 3도 동률이면 단순한 `cls_linear`를 고른다.

## 실행 방법

### 환경 준비 (새 컴퓨터)
- Python 3.12에서 사용했다. 패키지 버전은 `requirements.txt`에 있다.
  - 실험 1 본 학습(baseline + 수정안)은 데스크톱(i7-10700 CPU, Python 3.14.4, 같은 패키지 버전)에서 돌렸다.
- torch는 원래 CPU 빌드다. GPU가 있으면 pytorch.org 안내대로 CUDA 빌드를 설치한다.

```bash
git clone https://github.com/TranserZ/DNN_Assignment4.git
cd DNN_Assignment4
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python Experiment/Code/evaluate.py                    # 환경 확인 (검증 3개 통과하면 OK)
```

- `Data/*.csv`는 저장소에 포함되어 있어 바로 쓸 수 있다.
  - `python Data/data_check.py`로 다시 만들어도 같은 split이 나온다 (seed 42).

### 명령어
아래 명령은 저장소 최상위(Assignment 4) 폴더에서 실행한다.

```bash
python Data/data_check.py                                         # 데이터 분할/저장 + 분석 수치 (약 2분)
python Data/plot_data_check.py                                    # 분석 그래프
python Experiment/Code/evaluate.py                                # 채점 함수 검증 (파일을 만들지 않음)
python Experiment/Code/Experiment_1/train_transformer.py          # 실험 1 baseline 1개 학습
SETTING=pool_max POOLING=max python Experiment/Code/Experiment_1/train_transformer.py   # 수정안 1개
bash Experiment/Code/Experiment_1/run_all.sh                      # 실험 1 전체 (설정 10개, 4개씩 동시 실행)
python Experiment/Results/Experiment_1/Code/plot_experiment1.py   # 실험 1 그림
python Experiment/Code/Experiment_2/score_bert_mlm.py            # 실험 2 BERT 점수 계산 (CPU 약 7시간, GPU면 빠름)
python Experiment/Code/Experiment_2/zero_shot.py                 # 실험 2 방법 개발 + 결과 저장
python Experiment/Results/Experiment_2/Code/plot_experiment2.py   # 실험 2 그림
# 실험 3: Experiment/Code/Experiment_3/bert_finetune.ipynb 를 Colab(T4 GPU)에서 실행
#        → 결과 zip을 Experiment/Results/ 에 압축 해제
python Experiment/Results/Experiment_3/Code/plot_experiment3.py   # 실험 3 그림
```

## 진행 규칙
- 실험 결과는 실험 번호별 `Results/Experiment_N/` 아래에 저장한다.
- 하루 작업이 끝나면 `History/YYYY-MM-DD.md`에 한 일, 시행착오, 다음 할 일을 기록한다.
- 마감: 2026-12-10
