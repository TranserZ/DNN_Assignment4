# Assignment 4: 뉴스 주제 분류 (AG News) 핵심 정리

> 원본: `Assignment 4 _ News topic classification.pdf` (SWE-3052, 2026 가을)

## 한 줄 요약
- 뉴스 기사를 **4개 주제** 중 하나로 분류하는 과제다.
- 같은 문제를 **3가지 방법**으로 풀고 결과를 비교해 보고한다.
  1. 수업에서 만든 Transformer
  2. 학습시키지 않은 BERT
  3. 학습시킨(fine-tuning) BERT

## 데이터
- HuggingFace `fancyzhx/ag_news`를 `datasets` 라이브러리로 불러온다.
- 클래스: `0` World, `1` Sports, `2` Business, `3` Sci/Tech
- 크기: train 120,000개 / test 7,600개 (클래스별 개수가 같음)
- **test split으로 평가**한다.

## 실험 1: 수업 Transformer (lab10, week13)
- AG News train으로 학습하고 **test accuracy**와 **학습 곡선**(train trajectory)을 보고한다.
- **baseline + 수정안 최소 2개**를 하고, 수정안마다 **ablation**을 꼼꼼히 한다.
- 수정 예시 (이 밖의 수정도 됨, 대신 명확하게 설명할 것):
  - 모델 변경: 레이어 추가, 내부 차원 변경
  - 토크나이저 변경
  - pooling 변경 (수업 코드는 위치별 mean pooling)

## 실험 2: BERT-large, 학습 없이 분류
- 모델: `google-bert/bert-large-uncased`
- **학습(가중치 업데이트) 없이** 분류해야 한다.
- 힌트: PET 논문 (https://arxiv.org/pdf/2001.07676)
  - 핵심 아이디어: 분류 문제를 **빈칸 채우기 문제**로 바꾼다.
  - 예: `"{기사}. This news is about [MASK]."`를 넣고, BERT가 `[MASK]`에 "sports"를 넣을 확률이 가장 높으면 Sports로 분류한다.
- 보고: 방법을 어떻게 개발했는지와 성능을 **자세히** 설명한다.

## 실험 3: BERT fine-tuning
- 사전학습된 BERT를 AG News로 **추가 학습**해서 분류한다.
- 자유롭게 바꿀 수 있는 것:
  - pooling 방식 직접 설계
  - 모듈 추가 (예: 분류 head를 MLP로)
- 모델: bert-large 또는 더 작은 `google-bert/bert-base-uncased`
- 보고: 방법 개발 과정과 **test 성능**

## 보고서 필수 항목 (모든 실험 공통)
1. 클래스별 **precision, recall, F1**
2. **accuracy**
3. 실험 설정별 상세 내용 (**하이퍼파라미터 포함**)
4. 학습 실험의 **학습 로그** (valid accuracy, train loss 등)
5. **다중 클래스를 왜 이렇게 평가하는지** 짧은 이유 (이진 분류와 비교)

## 용어
- **precision (정밀도)**: 모델이 "A"라고 예측한 것 중 실제로 A인 비율
- **recall (재현율)**: 실제 A 중에서 모델이 A라고 맞힌 비율
- **F1**: precision과 recall의 조화평균. 둘 다 높아야 높게 나온다.
- **ablation**: 변경 하나만 넣거나 빼서 그 변경의 효과만 확인하는 실험
- **pooling**: 토큰마다 나온 벡터 여러 개를 문장 벡터 하나로 합치는 방법 (평균, 최댓값, `[CLS]` 토큰 등)
- **fine-tuning**: 사전학습된 모델을 우리 데이터로 이어서 학습시키는 것

## 제출
- 제출물:
  - jupyter 노트북 + 보고서
  - 로컬에서 돌렸다면 코드 + README (재현용)
- 전부 zip으로 묶는다: `{StudentID}_{StudentName}_assignment4.zip`
- **"Add Another File"로 보고서를 한 번 더 따로 제출**한다 (zip 1개 + 보고서 1개).
- **마감: 12월 10일**
- **표절이 발견되면 F**

## 기타
- skeleton 코드는 없다. 수업(lab) 코드는 재사용해도 된다 → `Docs/Backup/transformer.py`
- Colab에서 학습 중 연결이 끊기는 등 하드웨어 문제가 생기면 train 크기를 줄이거나 학습하는 파라미터 수를 줄인다.
- 질문은 Q&A 게시판이나 TA에게 한다.
