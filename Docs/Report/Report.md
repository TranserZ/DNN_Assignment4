<!--
Assignment 4 보고서 뼈대 (2026-12-03 생성)
- 구성과 표 형식은 Assignment 1 Report를 따랐다: [N] 절 → 설정 표 → 결과 표와 그림 → 최종 선택 근거 → 분석과 한계.
- 표의 숫자는 Experiment/Results/*/Data 의 csv에서 스크립트로 채웠다. 단위는 % (소수 둘째 자리).
- "> ✏️"로 시작하는 블록은 쓸 내용 메모다. 영어 본문으로 바꿔 쓴 뒤 지운다.
- 그림은 이 파일 위치(Docs/Report/) 기준 상대 경로로 연결했다. 캡션은 초안이다.
- 과제 필수 항목 위치
  (1) 클래스별 precision / recall / F1 → 2.4, 3.3, 4.3, 5.1
  (2) accuracy → 같은 표들
  (3) 설정별 하이퍼파라미터 → 2.1.2, 2.2.2, 3.1, 4.1, 4.2, 부록 A
  (4) 학습 로그 (train loss, valid accuracy) → 2.4, 4.3, 부록 B
  (5) 다중 클래스를 클래스별로 평가하는 이유 → 1.3
-->

Min-gi Jo 2022312017

Computer Science and Engineering

Introduction to Deep Neural Network

# Assignment 4 Report: News Topic Classification (AG News)

**Table of Contents**

1. Common Setup
   - 1.1 Dataset and Split
   - 1.2 Evaluation Metrics
   - 1.3 Why Multiclass Classification Is Evaluated per Class
2. Experiment 1: Lab Transformer
   - 2.1 Baseline Model
   - 2.2 Approach
   - 2.3 Experiment Results
   - 2.4 Final Model
   - 2.5 Analysis and Discussion
3. Experiment 2: BERT-large without Training
   - 3.1 Method: Cloze-Style Prompting (PET)
   - 3.2 Method Development
   - 3.3 Results
   - 3.4 Analysis and Discussion
4. Experiment 3: Fine-tuned BERT
   - 4.1 Model and Training Configuration
   - 4.2 Approach: Pooling and Classification Head
   - 4.3 Results
   - 4.4 Analysis and Discussion
5. Comparison and Conclusion
   - 5.1 Comparison of the Three Approaches
   - 5.2 Common Error Patterns
   - 5.3 Limitations and Conclusion
- References
- Appendix A. Hyperparameters of Every Setting
- Appendix B. Training Logs
- Appendix C. Code and Reproduction

---

## [1] Common Setup

### 1.1 Dataset and Split

The AG News dataset (HuggingFace `fancyzhx/ag_news`) contains news articles in four classes: World, Sports, Business, and Sci/Tech. Every class has the same number of articles.

| Split | Size | Per class | Use |
|---|---:|---:|---|
| Train | 108,000 | 27,000 | Training |
| Validation | 12,000 | 3,000 | Choosing settings, early stopping |
| Test | 7,600 | 1,900 | Final evaluation only |

Configuration regarding the data split remained the same in every experiment:

1. 10% of the original 120,000 training articles were separated as the validation set (stratified by class, random seed 42).
2. The original 7,600-article test set was used only for final evaluation.
3. All three experiments used the same split. For Experiment 3, the split was recreated on Colab in the same way, and fingerprints were compared to confirm that it was identical.

Every setting was selected using the validation set only. The test set was used only to record the results.

Findings from the data analysis that were used in the experiments:

- Articles are short. With the lab tokenizer, the median length is 45 tokens, and only 0.5% of articles are cut at the maximum length of 128.
- Noise such as `#39;` (a broken apostrophe) and `&lt;b&gt;` makes up 5.6% of all tokens. → Basis of modification A in Experiment 1
- Business and Sci/Tech have the most similar word distributions (cosine similarity 0.62). → Errors were expected to concentrate between these two classes.

![Article length distribution](../../Data/Analysis/Figure/data_length_hist.png)

*Figure 1. Token length distribution of AG News articles (lab tokenizer). (선택: 넣지 않아도 됨)*

### 1.2 Evaluation Metrics

The same scoring function (`Experiment/Code/evaluate.py`, based on scikit-learn) was used in every experiment. The following values were reported for every setting:

- Precision, recall, and F1 of each class
- Macro average of each metric (all four classes weighted equally)
- Accuracy
- Confusion matrix (rows = true class, columns = predicted class)

For each class $c$, the counts are taken one-vs-rest:

- $TP_c$: articles of class $c$ predicted as $c$
- $FP_c$: articles of other classes predicted as $c$
- $FN_c$: articles of class $c$ predicted as another class

$$\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}, \qquad \text{Recall}_c = \frac{TP_c}{TP_c + FN_c}, \qquad F1_c = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$

$$\text{Macro-}F1 = \frac{1}{4}\sum_{c} F1_c, \qquad \text{Accuracy} = \frac{\#\,\text{correct predictions}}{\#\,\text{all predictions}}$$

All values in the tables are percentages rounded to two decimal places.

### 1.3 Why Multiclass Classification Is Evaluated per Class

In binary classification, there is only one positive class. Therefore, a single pair of precision and recall describes the model. In multiclass classification, there is no single positive class. Therefore, each class is treated as the positive class in turn (one-vs-rest), and precision, recall, and F1 are computed for each class.

Per-class evaluation was used for three reasons:

1. Accuracy alone does not show which class is misclassified. For example, the final model of Experiment 1 achieved an accuracy of 92.08%, but its F1 score was 96.78% for Sports and 89.08% for Business.
2. Errors are not spread evenly. In Experiments 1 and 3, the most frequent errors occurred between Business and Sci/Tech. This can be seen only in per-class metrics and the confusion matrix.
3. The macro average weights every class equally. Therefore, a model cannot get a high score by predicting only the frequent classes well, which can happen with accuracy on imbalanced data.

Since the AG News test set is balanced (1,900 articles per class), macro-averaged recall is equal to accuracy. Therefore, macro recall gives no extra information in this assignment, and per-class values and macro F1 are needed to compare the classes.

---

## [2] Experiment 1: Lab Transformer

### 2.1 Baseline Model

#### 2.1.1 Baseline Architecture

The given baseline model is the encoder-only Transformer from Lab 10, which was originally built for IMDb sentiment classification. An article is converted to token IDs, and each token becomes a 128-dimensional vector through the embedding and the Transformer encoder. Next, the token vectors are combined into one sentence vector by mean pooling, and a linear layer predicts one of the four classes. Code is structured as follows:

> ✏️ 코드 캡처: `Experiment/Code/Experiment_1/train_transformer.py`의 `TransformerClassifier`

The input is processed in the following order (B = batch size, T = number of tokens, T ≤ 128):

1. Token IDs: (B, T)
2. Token embedding (vocabulary 20,000) + learned position embedding (128 positions) → (B, T, 128)
3. Dropout 0.1
4. Transformer encoder: 2 layers, 4 attention heads, feed-forward dimension 256, padding tokens masked → (B, T, 128)
5. Mean pooling over non-padding tokens → (B, 128)
6. Linear layer → (B, 4) logits

Only two parts were changed from the lab code:

1. The output layer was changed from 2 classes (IMDb) to 4 classes (AG News).
2. The fixed 5 epochs were replaced by early stopping. The reason is explained in 2.2.1.

#### 2.1.2 Baseline Training Configuration

| Configuration | Baseline setting |
|---|---|
| Tokenizer | Lab regex tokenizer (lowercase, words + punctuation) |
| Vocabulary | 20,000 most frequent training tokens (incl. PAD, UNK) |
| Max sequence length | 128 |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Encoder layers | 2 |
| Feed-forward dimension | 256 |
| Dropout | 0.1 |
| Pooling | Mean over non-padding tokens |
| Classifier | Linear 128 → 4 |
| Parameters | 2,841,860 |
| Loss | Cross-entropy |
| Optimizer | AdamW, learning rate 3e-4 |
| Gradient clipping | 1.0 |
| Batch size | 32 |
| Epochs | Max 15, early stopping on validation loss (patience 2), best weights restored |
| Random seed | 42 |
| Device | CPU (Intel i7-10700, 2 threads per run) |

### 2.2 Approach

#### 2.2.1 Reason for the Approach

My approach: One-factor-at-a-time approach (changing one variable at a time from the baseline while keeping all other settings fixed)

I chose this method because the effect of each modification can be observed separately. In addition, two things were added to make the comparison fair.

First, every model was trained until convergence. With the lab setting (fixed 5 epochs), the validation loss was still decreasing at epoch 5 (0.285 → 0.272), and the model reached 90.98% validation accuracy and 90.89% test accuracy. If models that are not fully trained are compared, the effect of a modification is mixed with the effect of training length. Therefore, early stopping was used instead of a fixed number of epochs.

Second, the baseline was trained with three random seeds. Changing only the seed changes the result, so this variation was measured first and used to judge whether a modification has a real effect.

#### 2.2.2 Experimental Design

Configuration regarding the data and training remained the same:

1. The same data split was used (Section 1.1).
2. Every setting started from a newly initialized model.
3. Every setting was trained for up to 15 epochs with early stopping (patience 2), and the weights with the lowest validation loss were restored.
4. A fixed random seed of 42 was used, except for the two seed runs.

These settings were tested:

| Group | Setting | What changed from the baseline | Motivation |
|---|---|---|---|
| Seed noise | `baseline_seed1`, `baseline_seed2` | Random seed 1, 2 | Measure run-to-run variation |
| A. Text cleaning | `clean` | Remove HTML tags and entities (`#39;`, `&quot;`, `&lt;b&gt;`, ...) before tokenization | Noise is 5.6% of all tokens |
| B. Vocabulary size | `vocab_10k`, `vocab_30k`, `vocab_50k` | Vocabulary 10k / 30k / 50k | Rare words such as company and product names become UNK at 20k |
| C. Pooling | `pool_max` | Max over non-padding tokens | Mean pooling weighs every token equally |
| | `pool_cls` | Prepend a `<cls>` token and use its output | |
| | `pool_attn` | Learned attention pooling: score per token with Linear(128 → 1), softmax-weighted sum (+129 parameters) | |
| D. Combination | `pool_attn_vocab50k` | Best of C + best of B | Check whether the two gains add up |

The following procedure was applied to every setting:

1. Change one variable while keeping all other settings fixed.
2. Train the model from scratch.
3. Record the training and validation loss and accuracy for every epoch.
4. Evaluate the restored model on the test set.
5. Save the learning curve and the test confusion matrix.
6. Compare the result with the baseline seed range.

The following rules were used to judge the results:

- Effect: A modification was considered effective only if both its validation and test accuracy were outside the baseline seed range (validation 91.40–91.53%, test 90.93–91.71%).
- Final selection: The final setting was chosen by validation accuracy. If the gap to the best setting was smaller than the largest gap between baseline seeds (16 of 12,000 validation articles), the two settings were treated as equal, and the one with fewer parameters was chosen.

### 2.3 Experiment Results

#### 2.3.1 Baseline and Seed Noise

| Run | Seed | Epochs (best / run) | Val acc | Test acc | Test macro F1 |
|---|---:|---:|---:|---:|---:|
| baseline | 42 | 7 / 9 | 91.53 | 91.71 | 91.69 |
| baseline_seed1 | 1 | 5 / 7 | 91.40 | 90.93 | 90.91 |
| baseline_seed2 | 2 | 7 / 9 | 91.47 | 91.47 | 91.49 |
| **3-seed mean** | | | **91.47** | **91.37** | **91.36** |
| range (min–max) | | | 91.40–91.53 | 90.93–91.71 | |

Changing only the random seed changed the test accuracy by up to 0.78%p. This is about the same size as the effects of the modifications below (up to +0.71%p). Since seed 42 gave the highest result of the three seeds, the 3-seed mean was used as the baseline for comparison. Δ in the following tables is the difference from this mean.

![Accuracy of each setting](../../Experiment/Results/Experiment_1/Figure/comparison_accuracy.png)

*Figure 2. Validation and test accuracy of each setting compared with the baseline (3-seed mean). The grey band is the baseline seed range.*

#### 2.3.2 Effect of Text Cleaning (A)

| Tested configuration | Params | Val acc | Test acc | Test macro F1 | Δval / Δtest | Both outside seed range |
|---|---:|---:|---:|---:|---|---|
| raw text (baseline, 3-seed mean) | 2.84M | 91.47 | 91.37 | 91.36 | (reference) | – |
| clean text (clean) | 2.84M | 91.33 | 91.26 | 91.24 | −0.13 / −0.11 | No |

Text cleaning did not improve the result. Its validation accuracy was even lower than the seed range, and its test accuracy was inside the range.

#### 2.3.3 Effect of Vocabulary Size (B)

| Tested configuration | Params | Val acc | Test acc | Test macro F1 | Δval / Δtest | Both outside seed range |
|---|---:|---:|---:|---:|---|---|
| 10k (vocab_10k) | 1.56M | 91.67 | 91.51 | 91.49 | +0.20 / +0.14 | No |
| 20k (baseline, 3-seed mean) | 2.84M | 91.47 | 91.37 | 91.36 | (reference) | – |
| 30k (vocab_30k) | 4.12M | 91.59 | 91.63 | 91.61 | +0.13 / +0.26 | No |
| 50k (vocab_50k) | 6.68M | **92.03** | 92.00 | 91.98 | +0.56 / +0.63 | Yes |

Only the 50k vocabulary was outside the seed range on both validation and test. The 10k and 30k vocabularies were higher on validation, but their test accuracy was inside the seed range. Therefore, accuracy did not increase steadily with vocabulary size. The 50k vocabulary also increased the number of parameters by 2.4 times.

#### 2.3.4 Effect of Pooling (C)

| Tested configuration | Params | Val acc | Test acc | Test macro F1 | Δval / Δtest | Both outside seed range |
|---|---:|---:|---:|---:|---|---|
| mean (baseline, 3-seed mean) | 2.84M | 91.47 | 91.37 | 91.36 | (reference) | – |
| max (pool_max) | 2.84M | 91.74 | 91.63 | 91.61 | +0.28 / +0.26 | No |
| cls (pool_cls) | 2.84M | 91.55 | 91.87 | 91.85 | +0.08 / +0.50 | Yes (weak) |
| attention (pool_attn) | 2.84M | **91.90** | 92.08 | 92.06 | +0.43 / +0.71 | Yes |

Attention pooling gave the largest improvement in this group, with both values outside the seed range. By the rule, CLS pooling was also effective, but its validation accuracy was only 2 articles (0.02%p) above the seed range, so this evidence is weak. Max pooling was higher on validation, but its test accuracy was inside the seed range.

#### 2.3.5 Combination (D)

| Tested configuration | Params | Val acc | Test acc | Test macro F1 | Δval / Δtest | Both outside seed range |
|---|---:|---:|---:|---:|---|---|
| attention pooling (pool_attn) | 2.84M | 91.90 | 92.08 | 92.06 | +0.43 / +0.71 | Yes |
| 50k vocabulary (vocab_50k) | 6.68M | **92.03** | 92.00 | 91.98 | +0.56 / +0.63 | Yes |
| attention pooling + 50k vocabulary (pool_attn_vocab50k) | 6.68M | 91.60 | 91.68 | 91.67 | +0.13 / +0.31 | No |

The combination of the two effective modifications was lower than either modification alone, and its test accuracy was inside the seed range. The two gains did not add up.

![Per-class F1 change](../../Experiment/Results/Experiment_1/Figure/comparison_f1_delta.png)

*Figure 3. Change in per-class test F1 compared with the baseline (3-seed mean).*

#### 2.3.6 Summary of Individual Experiments

| Group | Variable | Tested values | Best value (validation) | Effect beyond seed noise |
|---|---|---|---|---|
| A | Text cleaning | raw, clean | raw (baseline) | No |
| B | Vocabulary size | 10k, 20k, 30k, 50k | 50k | Yes |
| C | Pooling | mean, max, cls, attention | attention | Yes (cls: weak) |
| D | Combination | attention + 50k | – | No (not additive) |

In summary, attention pooling and the 50k vocabulary were the two modifications whose effects were clearly larger than the seed noise. For both, the largest F1 gains were in Business and Sci/Tech (Figure 3). Text cleaning did not help, and combining the two effective modifications did not add up.

### 2.4 Final Model

#### 2.4.1 Final Configuration

The final setting was selected with the rule in 2.2.2. The 50k vocabulary achieved the highest validation accuracy, but its gap to attention pooling was only 15 articles out of 12,000. This is smaller than the largest gap between baseline seeds (16 articles), so the two settings were treated as equal.

| Setting | Val acc | Correct (of 12,000) | Parameters | Test acc |
|---|---:|---:|---:|---:|
| vocab_50k | 92.03 | 11,043 | 6,681,860 | 92.00 |
| pool_attn | 91.90 | 11,028 | 2,841,989 | 92.08 |

Although the 50k vocabulary achieves a slightly higher validation accuracy, it uses 2.4 times as many parameters. Therefore, attention pooling was selected as the final model. The final model uses the baseline configuration in 2.1.2, except for the pooling:

| Configuration | Baseline | Final model |
|---|---|---|
| Pooling | Mean over non-padding tokens | Attention pooling (Linear 128 → 1, softmax-weighted sum) |
| Parameters | 2,841,860 | 2,841,989 |

#### 2.4.2 Performance Comparison

Per-class test results of the baseline (seed 42) and the final model (%):

| Class | Baseline Precision | Baseline Recall | Baseline F1 | Final Precision | Final Recall | Final F1 |
|---|---:|---:|---:|---:|---:|---:|
| World | 91.71 | 93.16 | 92.43 | 93.42 | 91.21 | 92.30 |
| Sports | 96.21 | 97.47 | 96.84 | 95.40 | 98.21 | 96.78 |
| Business | 87.36 | 89.16 | 88.25 | 89.48 | 88.68 | 89.08 |
| Sci/Tech | 91.58 | 87.05 | 89.26 | 89.93 | 90.21 | 90.07 |
| Macro avg | 91.72 | 91.71 | 91.69 | 92.06 | 92.08 | 92.06 |
| Accuracy | | | 91.71 | | | 92.08 |

The final model improved test accuracy from 91.71% to 92.08%, which is +0.71%p over the 3-seed mean. Since seed 42 was the best of the three baseline seeds, this comparison is conservative. Most of the improvement came from Business (F1 88.25 → 89.08) and Sci/Tech (F1 89.26 → 90.07). Sci/Tech recall increased the most (87.05 → 90.21). Not every value improved: World recall decreased from 93.16% to 91.21%.

![Baseline learning curve](../../Experiment/Results/Experiment_1/Figure/baseline_curve.png)

*Figure 4. Learning curve of the baseline (seed 42).*

![pool_attn learning curve](../../Experiment/Results/Experiment_1/Figure/pool_attn_curve.png)

*Figure 5. Learning curve of the final model (pool_attn).*

Both models stopped two epochs after the epoch with the lowest validation loss (baseline: epoch 7, final model: epoch 8), and the weights of that epoch were restored. After that epoch, the training loss kept decreasing while the validation loss increased, which shows the start of overfitting. The values of every epoch are listed in Appendix B.

![pool_attn confusion matrix](../../Experiment/Results/Experiment_1/Figure/pool_attn_confusion.png)

*Figure 6. Test confusion matrix of the final model (pool_attn).*

The total number of test errors decreased from 630 to 602. The most frequent errors were still between Business and Sci/Tech, but their number decreased from 275 to 250 (Business → Sci/Tech 134, Sci/Tech → Business 116).

### 2.5 Analysis and Discussion

> ✏️ 쓸 내용 (Assignment 1의 4.3처럼 소제목 2~3개)
> - 2.5.1 무엇이 왜 도움이 됐나
>   - attention pooling: 모든 토큰을 같은 비중으로 섞지 않고, 회사명·기술 용어처럼 클래스를 가르는 단어에 가중치를 더 준다. 파라미터는 129개만 늘었다.
>   - 사전 50k: 20k에서는 UNK가 되던 고유명사가 살아난다. 대신 파라미터 2.4배, 학습도 가장 오래 걸렸다.
> - 2.5.2 무엇이 도움이 안 됐나: clean, 사전 10k/30k, 조합
>   - 조합이 안 더해진 이유 후보: (1) 단독 효과 일부가 seed 운이었을 수 있다 (수정안은 seed 1개씩) (2) 큰 사전의 드문 단어 임베딩에 attention이 가중치를 주면 과적합 쪽으로 갈 수 있다. 이번 실험으로는 구별할 수 없다.
> - 2.5.3 한계: 수정안 효과(+0.6~0.7%p)가 seed 잡음(0.78%p)과 비슷한 크기다. one-factor-at-a-time이라 변수 간 상호작용은 조합 1개만 확인했다.

---

## [3] Experiment 2: BERT-large without Training

### 3.1 Method: Cloze-Style Prompting (PET)

> ✏️ 쓸 내용 (과제가 "방법을 어떻게 개발했는지 자세히"를 요구)
> - 아이디어 (PET [1]): 분류 문제를 빈칸 채우기로 바꾼다. 기사를 빈칸 하나가 있는 문장 틀(pattern)에 넣고, BERT의 masked language model이 `[MASK]` 자리에 넣을 단어의 확률을 본다.
> - 클래스와 단어를 잇는 목록(verbalizer)으로 단어 확률을 클래스 점수로 바꾼다.
> - 모델 가중치는 바꾸지 않는다 (`google-bert/bert-large-uncased`, 추론만).

For an article $x$, a pattern $P$ and the verbalizer words $V_c$ of class $c$:

$$s_P(c \mid x) = \frac{1}{|V_c|} \sum_{w \in V_c} p_{\text{MLM}}\big([\text{MASK}] = w \mid P(x)\big), \qquad \hat{y} = \arg\max_c \, s_P(c \mid x)$$

With content-free calibration [2], the scores are normalized over the four classes and divided by the average score on content-free inputs ("N/A" and an empty string):

$$\tilde{s}_P(c \mid x) = \log \hat{s}_P(c \mid x) - \log \frac{1}{|X_{cf}|}\sum_{x' \in X_{cf}} \hat{s}_P(c \mid x')$$

With a pattern ensemble, $\tilde{s}_P$ is averaged over the chosen patterns before the argmax.

**Patterns** ($x$ = article text)

| ID | Pattern | Source |
|---|---|---|
| P1 | `[MASK] : x` | PET [1], adapted (no title/body split) |
| P2 | `[MASK] - x` | PET [1], adapted |
| P3 | `x ( [MASK] )` | PET [1], adapted |
| P4 | `[MASK] News : x` | PET [1], adapted |
| P5 | `[ Category : [MASK] ] x` | PET [1], adapted |
| P6 | `x This news is about [MASK] .` | Example in the assignment |

**Verbalizers** (each word is a single token in the BERT vocabulary)

| Class | `pet` (1 word) | `multi4` (4 words) | `all8` adds |
|---|---|---|---|
| World | world | world, politics, international, government | global, war, foreign, military |
| Sports | sports | sports, sport, game, football | games, baseball, athletics, soccer |
| Business | business | business, economy, finance, market | money, economic, financial, company |
| Sci/Tech | tech | tech, technology, science, computer | internet, software, computing, space |

> ✏️ 쓸 내용 (실험 설정)
> - 단계 1 `score_bert_mlm.py`: 모든 (패턴 6개 × 후보 단어 32개)의 `[MASK]` log 확률을 한 번만 계산해 저장한다. 원문/clean 두 가지.
> - 단계 2 `zero_shot.py`: 저장된 점수로 방법을 고른다 (몇 초). BERT를 다시 돌리지 않는다.
> - 개발용 validation은 2,000개(클래스별 500개)로 줄였다: CPU에서 기사당 약 0.2초, 전체 115,200회 계산에 약 6.4시간. test는 7,600개 전부.
> - 기사 부분은 최대 120 토큰 (패턴 단어와 특수 토큰을 더해 약 128)
> - 후보 단어는 클래스 이름, 비슷한 말, 대표 세부 주제로 직접 골랐다 (한계는 3.4).

### 3.2 Method Development

Each step keeps the best option of the previous steps and changes one choice. Options are compared on validation accuracy only; for steps 2–4 the best pattern is re-selected for each option.

| Step | Options compared (val acc) | Chosen | Val acc | Test acc |
|---|---|---|---:|---:|
| 1. Pattern | P1 56.20, P2 51.45, P3 39.45, P4 44.75, P5 49.35, P6 26.95 | P1 | 56.20 | 56.28 |
| 2. Verbalizer | pet (P1) 56.20, multi4 (P1) 69.35, all8 (P1) 73.90 | `all8` (P1) | 73.90 | 74.96 |
| 3. Calibration | none (P1) 73.90, content_free (P6) 79.15, val_prior (P1) 77.60 | `content_free` (P6) | 79.15 | 78.87 |
| 4. Text | raw (P6) 79.15, clean (P6) 78.95 | `raw` (P6) | 79.15 | 78.87 |
| 5. Pattern ensemble | top1 (P6) 79.15, top3 (P6+P5+P4) 80.35, all (P6+P5+P4+P2+P1+P3) 77.70 | `top3` (P6+P5+P4) | 80.35 | 80.91 |

> ✏️ 쓸 내용 (단계마다 1~2문장: 무엇을 비교했고, 왜 그런 결과가 나왔나)
> - 1 패턴: P1이 최고(56.20). P6(과제 예시 문장)은 26.95%로 거의 한 클래스만 찍었다.
> - 2 verbalizer: 가장 큰 효과(+17.7%p). 단어 하나(예: "tech")는 BERT가 그 자리에 잘 쓰지 않는 단어일 수 있다. 여러 단어의 평균 확률은 이 치우침을 줄인다.
> - 3 보정: +5.3%p. BERT는 패턴마다 특정 단어를 원래부터 선호한다. 내용 없는 입력의 점수로 나누면 이 선호가 빠진다. P6는 `all8`에서 보정 전 56.3% → content-free 보정 후 79.15%로 단일 패턴 최고가 되었다.
> - 4 텍스트: clean은 78.95%로 조금 낮아 원문을 유지했다 (실험 1의 clean 결과와 같은 방향).
> - 5 앙상블: 상위 3개 평균이 +1.2%p. 6개 전부는 77.70%로 오히려 낮다 (약한 패턴이 섞이면 손해).

![Method development steps](../../Experiment/Results/Experiment_2/Figure/exp2_steps.png)

*Figure 7. Validation and test accuracy after each development step. The dashed line is chance (25%).*

![Single-pattern combinations](../../Experiment/Results/Experiment_2/Figure/exp2_grid.png)

*Figure 8. Validation accuracy of every single-pattern combination of verbalizer and calibration (raw text).*

### 3.3 Results

Final method: raw text + `all8` verbalizer + content-free calibration + average of P6, P5 and P4.

**Final method, test set (%)**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| World | 72.42 | 91.89 | 81.00 | 1,900 |
| Sports | 92.54 | 86.89 | 89.63 | 1,900 |
| Business | 76.12 | 76.00 | 76.06 | 1,900 |
| Sci/Tech | 86.74 | 68.84 | 76.76 | 1,900 |
| macro avg | 81.96 | 80.91 | 80.86 | 7,600 |
| accuracy |  |  | 80.91 | 7,600 |

![Experiment 2 confusion matrix](../../Experiment/Results/Experiment_2/Figure/exp2_confusion.png)

*Figure 9. Test confusion matrix of the final zero-shot method.*

> ✏️ 쓸 내용
> - World는 recall이 높지만(91.89) precision이 낮다(72.42) → 다른 클래스 기사가 World로 많이 끌려온다.
> - Sci/Tech recall이 가장 낮다(68.84).

### 3.4 Analysis and Discussion

> ✏️ 쓸 내용
> - 학습 없이 80.91%: 무작위(25%)보다 훨씬 높지만, 학습한 모델(실험 1, 3)보다 11~14%p 낮다.
> - 효과 크기 순서: verbalizer(+17.7%p) > 보정(+5.3%p) > 앙상블(+1.2%p). 텍스트 정리는 효과 없음.
> - 학습한 모델과 다른 오류: World 쪽으로 쏠린다 (Business → World 274, Sci/Tech → World 233). "global", "international" 같은 단어가 경제·기술 기사에도 잘 어울리기 때문으로 보인다.
> - validation으로 고른 방법이 test에서도 유지됐다: 단계마다 val과 test 차이가 ±1%p 이내.
> - 한계
>   - 후보 단어는 직관으로 골랐다. 데이터로 단어를 자동으로 찾는 방법은 시도하지 않았다.
>   - 개발용 validation이 2,000개라 작은 차이(±1%p)는 잡음일 수 있다.
>   - 단계별 greedy 선택이라 모든 조합의 최적은 아니다 (예: 보정 없음 단계에서 고른 P1은 나중에 P6로 바뀜).

---

## [4] Experiment 3: Fine-tuned BERT

### 4.1 Model and Training Configuration

| Configuration | Setting |
|---|---|
| Pretrained model | `google-bert/bert-base-uncased` (all weights fine-tuned) |
| Tokenizer | BERT WordPiece, max length 128, raw text |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01 (none on bias and LayerNorm) |
| Learning-rate schedule | Linear warmup (6% of steps) + linear decay |
| Batch size | 32 |
| Epochs | 2 (weights with the lowest validation loss are kept) |
| Dropout before the head | 0.1 |
| Gradient clipping | 1.0 |
| Precision | fp16 mixed precision |
| Random seed | 42 |
| Hardware | Google Colab, Tesla T4 |

> ✏️ 쓸 내용: bert-large 대신 bert-base를 쓴 이유 (Colab T4에서 설정 3개를 각각 약 23분에 돌릴 수 있는 크기). 학습 데이터는 108,000개 전부 사용.

### 4.2 Approach: Pooling and Classification Head

| Setting | Pooling | Classification head | Params | Purpose |
|---|---|---|---:|---|
| `cls_linear` | [CLS] vector | Linear 768 → 4 | 108.89M | Baseline |
| `mean_linear` | Mean over non-padding tokens | Linear 768 → 4 | 108.89M | Effect of pooling |
| `cls_mlp` | [CLS] vector | MLP 768 → 256 → 4 (GELU) | 109.09M | Effect of an extra module |

> ✏️ 쓸 내용
> - `cls_linear`가 baseline (BERT 논문 [3]의 분류 방식).
> - 한 번에 하나만 바꿨다: pooling만 바꾼 `mean_linear`, head만 바꾼 `cls_mlp` (실험 1과 같은 one-factor-at-a-time).
> - MLP head: Dropout → Linear(768 → 256) → GELU → Dropout → Linear(256 → 4)

### 4.3 Results

| Setting | Val acc | Test acc | Test macro F1 | Best val loss | Test loss | Train time (min) |
|---|---:|---:|---:|---:|---:|---:|
| `cls_linear` | 94.63 | 94.58 | 94.58 | 0.1704 | 0.1754 | 23 |
| `mean_linear` | 94.58 | 94.55 | 94.56 | 0.1673 | 0.1714 | 23 |
| `cls_mlp` | 94.63 | 94.43 | 94.44 | 0.1711 | 0.1783 | 23 |

**Training log**

| Setting | Epoch | Train loss | Train acc | Val loss | Val acc | Epoch time (min) |
|---|---:|---:|---:|---:|---:|---:|
| `cls_linear` | 1 | 0.2446 | 91.29 | 0.1711 | 94.37 | 11.5 |
|  | 2 | 0.1233 | 95.92 | 0.1704 | 94.63 | 11.7 |
| `mean_linear` | 1 | 0.2469 | 91.28 | 0.1767 | 94.07 | 11.6 |
|  | 2 | 0.1239 | 95.91 | 0.1673 | 94.58 | 11.6 |
| `cls_mlp` | 1 | 0.2610 | 91.33 | 0.1780 | 93.88 | 11.5 |
|  | 2 | 0.1296 | 95.87 | 0.1711 | 94.63 | 11.5 |

**Final model: `cls_linear`, test set (%)**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| World | 96.28 | 95.47 | 95.88 | 1,900 |
| Sports | 98.84 | 98.63 | 98.74 | 1,900 |
| Business | 92.53 | 90.68 | 91.60 | 1,900 |
| Sci/Tech | 90.76 | 93.53 | 92.12 | 1,900 |
| macro avg | 94.60 | 94.58 | 94.58 | 7,600 |
| accuracy |  |  | 94.58 | 7,600 |

![cls_linear learning curve](../../Experiment/Results/Experiment_3/Figure/cls_linear_curve.png)

*Figure 10. Learning curve of `cls_linear`.*

![cls_linear confusion matrix](../../Experiment/Results/Experiment_3/Figure/cls_linear_confusion.png)

*Figure 11. Test confusion matrix of `cls_linear`.*

> ✏️ 최종 선택: `cls_linear`와 `cls_mlp`가 val 94.63%로 같다 → 더 단순한 `cls_linear` (실험 1과 같은 규칙: 동률이면 단순한 쪽).

### 4.4 Analysis and Discussion

> ✏️ 쓸 내용
> - 세 설정의 차이는 0.15%p 이내라 의미 있는 차이로 볼 수 없다 (실험 1의 seed 잡음은 최대 0.78%p).
>   - 사전학습된 BERT가 이미 좋은 문장 표현을 만들기 때문에, 위에 얹는 pooling·head는 결과를 거의 바꾸지 못했다.
> - `mean_linear`의 val/test loss가 가장 낮다. 확률이 조금 더 잘 맞지만 정확도 차이는 없다.
> - `cls_mlp`는 파라미터가 0.2M 늘었지만 이득이 없고, 1 epoch에서는 가장 낮았다(93.88).
> - epoch: 세 설정 모두 val loss 최저가 마지막 epoch(2)였다 → 아직 조금씩 좋아지는 중이었다. 다만 val loss 개선 폭은 작았고(예: 0.171 → 0.170), train loss는 절반으로 줄었다. 더 학습하면 어떻게 될지는 확인하지 않았다.
> - 한계: seed 1개, 2 epoch 고정

---

## [5] Comparison and Conclusion

### 5.1 Comparison of the Three Approaches

| Approach | Training | Trained params | Val acc | Test acc | Test macro F1 |
|---|---|---:|---:|---:|---:|
| Exp 1: lab Transformer (`pool_attn`) | From scratch | 2.84M | 91.90 | 92.08 | 92.06 |
| Exp 2: BERT-large, cloze prompting | None | 0 | 80.35 | 80.91 | 80.86 |
| Exp 3: fine-tuned BERT-base (`cls_linear`) | Fine-tuning | 108.89M | 94.63 | 94.58 | 94.58 |

**Per-class test F1 (%)**

| Class | Exp 1 | Exp 2 | Exp 3 |
|---|---:|---:|---:|
| World | 92.30 | 81.00 | 95.88 |
| Sports | 96.78 | 89.63 | 98.74 |
| Business | 89.08 | 76.06 | 91.60 |
| Sci/Tech | 90.07 | 76.76 | 92.12 |
| macro F1 | 92.06 | 80.86 | 94.58 |

> ✏️ 쓸 내용
> - 순위: fine-tuning(94.58) > 직접 학습한 작은 모델(92.08) > 학습 없음(80.91)
> - 사전학습 + 우리 데이터로 추가 학습이 가장 좋았다. 실험 1 대비 +2.5%p, test 오류율은 7.92% → 5.42%로 약 32% 줄었다
> - 모든 방법에서 Sports가 가장 쉽고 Business가 가장 어렵다.

### 5.2 Common Error Patterns

Three most frequent errors of each final model on the test set (count, % of the true class):

| Approach | 1st | 2nd | 3rd |
|---|---|---|---|
| Exp 1: lab Transformer (`pool_attn`) | Business → Sci/Tech: 134 (7.1%) | Sci/Tech → Business: 116 (6.1%) | World → Business: 71 (3.7%) |
| Exp 2: BERT-large, cloze prompting | Sci/Tech → Business: 292 (15.4%) | Business → World: 274 (14.4%) | Sci/Tech → World: 233 (12.3%) |
| Exp 3: fine-tuned BERT-base (`cls_linear`) | Business → Sci/Tech: 134 (7.1%) | Sci/Tech → Business: 91 (4.8%) | World → Sci/Tech: 39 (2.1%) |

> ✏️ 쓸 내용
> - 학습한 모델(실험 1, 3)은 Business ↔ Sci/Tech 사이 오류가 가장 많다. 데이터 분석의 예상(두 클래스의 단어 유사도가 가장 높음)과 같다.
> - 학습 없는 BERT(실험 2)는 다른 클래스를 World로 잘못 분류하는 오류가 많다.

### 5.3 Limitations and Conclusion

> ✏️ 쓸 내용 (Assignment 1의 마지막 문단처럼 "찾은 설정은 이 절차 안에서의 최선"이라는 톤)
> - 수정안은 seed 1개씩만 돌렸다. 효과 크기가 seed 잡음과 비슷해서 결론은 이 한계 안에서만 유효하다.
> - one-factor-at-a-time이라 변수 간 상호작용은 거의 보지 않았다 (실험 1 조합 1개).
> - 실험 2는 개발용 validation 2,000개, 직접 고른 후보 단어
> - 실험 3은 2 epoch 고정, seed 1개
> - 결론 2~3문장

---

## References

[1] T. Schick and H. Schütze, "Exploiting Cloze Questions for Few Shot Text Classification and Natural Language Inference," EACL 2021. arXiv:2001.07676.

[2] Z. Zhao, E. Wallace, S. Feng, D. Klein, and S. Singh, "Calibrate Before Use: Improving Few-Shot Performance of Language Models," ICML 2021.

[3] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," NAACL 2019.

---

## Appendix A. Hyperparameters of Every Setting

**Experiment 1** (all other values are the baseline values in 2.1.2)

| Setting | Group | Pooling | Vocab | Clean text | Seed | Params | Epochs (best / run) | Stopping | Train time (h) |
|---|---|---|---:|---|---:|---:|---:|---|---:|
| `baseline` | – | mean | 20,000 | no | 42 | 2.84M | 7 / 9 | early stop (max 15, patience 2) | 2.8 |
| `baseline_seed1` | seed | mean | 20,000 | no | 1 | 2.84M | 5 / 7 | early stop (max 15, patience 2) | 1.7 |
| `baseline_seed2` | seed | mean | 20,000 | no | 2 | 2.84M | 7 / 9 | early stop (max 15, patience 2) | 1.6 |
| `clean` | A | mean | 20,000 | yes | 42 | 2.84M | 8 / 10 | early stop (max 15, patience 2) | 2.5 |
| `vocab_10k` | B | mean | 10,000 | no | 42 | 1.56M | 9 / 11 | early stop (max 15, patience 2) | 3.3 |
| `vocab_30k` | B | mean | 30,000 | no | 42 | 4.12M | 7 / 9 | early stop (max 15, patience 2) | 3.2 |
| `vocab_50k` | B | mean | 50,000 | no | 42 | 6.68M | 9 / 11 | early stop (max 15, patience 2) | 4.2 |
| `pool_max` | C | max | 20,000 | no | 42 | 2.84M | 7 / 9 | early stop (max 15, patience 2) | 2.8 |
| `pool_cls` | C | cls | 20,000 | no | 42 | 2.84M | 7 / 9 | early stop (max 15, patience 2) | 3.0 |
| `pool_attn` | C | attn | 20,000 | no | 42 | 2.84M | 8 / 10 | early stop (max 15, patience 2) | 3.2 |
| `pool_attn_vocab50k` | D | attn | 50,000 | no | 42 | 6.68M | 7 / 9 | early stop (max 15, patience 2) | 3.6 |
| `lab_5epoch` | reference | mean | 20,000 | no | 42 | 2.84M | 5 / 5 | fixed 5 | 0.6 |

Train times are not directly comparable: up to four runs shared the CPU at once, and `lab_5epoch` ran alone on a different machine.

**Experiment 2** (no training; final method)

| Item | Value |
|---|---|
| Model | `google-bert/bert-large-uncased` (weights unchanged) |
| Text | raw |
| Verbalizer | `all8`: World: world, politics, international, global, government, war, foreign, military; Sports: sports, sport, game, games, football, baseball, athletics, soccer; Business: business, economy, finance, money, market, economic, financial, company; Sci/Tech: tech, technology, science, computer, internet, software, computing, space |
| Calibration | content_free (inputs "N/A" and "") |
| Patterns | P6 `{x} This news is about [MASK] .`, P5 `[ Category : [MASK] ] {x}`, P4 `[MASK] News : {x}` |
| Max article tokens | 120 |
| Validation / test size | 2,000 / 7,600 |
| Selection | greedy on validation accuracy |

**Experiment 3**: common settings in 4.1, per-setting differences in 4.2.

## Appendix B. Training Logs

**Experiment 1, baseline (seed 42)**

| Epoch | Train loss | Train acc | Val loss | Val acc | Epoch time (min) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.6339 | 75.67 | 0.3976 | 86.12 | 20.0 |
| 2 | 0.3696 | 86.99 | 0.3289 | 88.98 | 18.4 |
| 3 | 0.3024 | 89.51 | 0.3072 | 89.92 | 18.4 |
| 4 | 0.2572 | 91.14 | 0.2856 | 90.58 | 18.5 |
| 5 | 0.2290 | 92.00 | 0.2725 | 90.91 | 18.3 |
| 6 | 0.2049 | 92.88 | 0.2741 | 91.03 | 18.4 |
| **7** | **0.1848** | **93.57** | **0.2581** | **91.53** | 18.5 |
| 8 | 0.1705 | 94.13 | 0.2613 | 91.69 | 18.4 |
| 9 | 0.1547 | 94.66 | 0.2723 | 91.72 | 19.0 |

Bold: epoch with the lowest validation loss (weights restored).

**Experiment 1, final model (`pool_attn`)**

| Epoch | Train loss | Train acc | Val loss | Val acc | Epoch time (min) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.6329 | 75.54 | 0.4082 | 86.28 | 20.0 |
| 2 | 0.3684 | 86.99 | 0.3391 | 88.50 | 18.3 |
| 3 | 0.2987 | 89.59 | 0.2939 | 89.86 | 18.6 |
| 4 | 0.2575 | 91.09 | 0.2762 | 90.45 | 18.5 |
| 5 | 0.2284 | 92.11 | 0.2690 | 91.10 | 18.5 |
| 6 | 0.2049 | 92.90 | 0.2658 | 91.33 | 18.5 |
| 7 | 0.1850 | 93.64 | 0.2735 | 91.72 | 18.4 |
| **8** | **0.1709** | **94.09** | **0.2501** | **91.90** | 18.2 |
| 9 | 0.1581 | 94.62 | 0.2569 | 91.90 | 18.9 |
| 10 | 0.1453 | 95.01 | 0.2753 | 91.79 | 21.3 |

Bold: epoch with the lowest validation loss (weights restored).

> ✏️ 다른 설정의 epoch별 기록: `Experiment/Results/Experiment_1/Data/{설정}/history.csv`, 학습 로그 `Experiment/Results/Experiment_1/Data/logs/`, 학습 곡선 `Experiment/Results/Experiment_1/Figure/{설정}_curve.png`. 실험 3은 4.3의 표, 노트북 출력, `Experiment/Results/Experiment_3/Data/{설정}/history.csv`. 실험 2는 학습이 없다 (점수 계산 로그: `Experiment/Results/Experiment_2/Data/logs/score_bert_mlm.log`).

## Appendix C. Code and Reproduction

> ✏️ 쓸 내용
> - 제출 zip: `2022312017_{이름}_assignment4.zip` (노트북, 코드, README), 보고서는 따로 한 번 더 제출
> - 파일 대응: 실험 1 `train_transformer.py` + `run_all.sh` / 실험 2 `score_bert_mlm.py` → `zero_shot.py` / 실험 3 `bert_finetune.ipynb` (Colab) / 공통 채점 `evaluate.py`
> - 재현 방법은 README 참고 (환경, 명령어)
