Min-gi Jo 2022312017

Computer Science and Engineering

Introduction to Deep Neural Network

# Assignment 4 Report: News Topic Classification (AG News)

Table of Contents:

1. Common Setup
   - 1.1 Dataset and Split
   - 1.2 Evaluation Metrics
2. Experiment 1: Lab Transformer
   - 2.1 Baseline Model
   - 2.2 Approach
   - 2.3 Experiment Results
   - 2.4 Final Model
3. Experiment 2: BERT-large without Training
   - 3.1 Method: Cloze-Style Prompting (PET)
   - 3.2 Method Development
   - 3.3 Results
4. Experiment 3: Fine-tuned BERT
   - 4.1 Model and Training Configuration
   - 4.2 Approach: Pooling and Classification Head
   - 4.3 Results
5. Comparison and Conclusion
   - 5.1 Comparison of the Three Approaches
   - 5.2 Limitations and Conclusion
- Appendix A. Hyperparameters of Every Setting

---

## 1. Common Setup

### 1.1 Dataset and Split

The AG News dataset (HuggingFace fancyzhx/ag_news) contains news articles in four classes: World, Sports, Business, and Sci/Tech. Every class has the same number of articles.

| Split | Size | Per class | Use |
|---|---:|---:|---|
| Train | 108,000 | 27,000 | Training |
| Validation | 12,000 | 3,000 | Choosing settings, early stopping |
| Test | 7,600 | 1,900 | Final evaluation only |

Configuration regarding the data split remained the same in every experiment:

1. 10% of the original 120,000 training articles were separated as the validation set (stratified by class, random seed 42).
2. The original test set (7,600 articles) was used only for the final evaluation.
3. All three experiments used the same split. For Experiment 3, the split was recreated on Colab in the same way, and it was confirmed to be identical to the local split.

Every setting was selected using the validation set only. The test set was used only to record the results.

Findings from the data analysis that were used in the experiments:

1. Articles are short. With the lab tokenizer, the median length is 45 tokens, and only 0.5% of articles are longer than 128 tokens. Therefore, the maximum length of 128 was kept.
2. Broken HTML entities and tags such as #39; (an apostrophe) and &lt;b&gt; make up 5.6% of all tokens. This is the reason text cleaning was tested in Experiment 1.
3. With a 20,000-word vocabulary, 52.8% of test articles contain at least one unknown word. With 50,000 words, this decreases to 20.5%. This is the reason the vocabulary size was tested in Experiment 1.
4. Business and Sci/Tech have the most similar word distributions (cosine similarity 0.62, the highest of all class pairs). Therefore, most errors were expected between these two classes.

### 1.2 Evaluation Metrics

The same scoring function (Experiment/Code/evaluate.py, based on scikit-learn) was used in every experiment. The following values were reported for every setting:

1. Precision, recall, and F1 of each class
2. Macro average of each metric (all four classes weighted equally)
3. Accuracy
4. Confusion matrix (rows: true class, columns: predicted class)

The metrics of each class are computed one-vs-rest. For a class c, TP is the number of articles of class c predicted as c, FP is the number of articles of other classes predicted as c, and FN is the number of articles of class c predicted as another class.

```
Precision=TP/(TP+FP)
```

```
Recall=TP/(TP+FN)
```

```
F1=(2×Precision×Recall)/(Precision+Recall)
```

```
"Macro F1"=1/4 ∑_c▒〖F1〗_c
```

Accuracy is the number of correct predictions divided by the number of all predictions. All values in the tables are percentages rounded to two decimal places.

Why multiclass classification is evaluated per class: In binary classification, there is only one positive class, so a single pair of precision and recall describes the model. In multiclass classification, there is no single positive class. Therefore, each class is treated as the positive class in turn (one-vs-rest), and precision, recall, and F1 are computed for each class. Per-class evaluation was needed for three reasons:

1. Accuracy alone does not show which class is misclassified. For example, the final model of Experiment 1 achieved 92.08% accuracy, but its F1 score was 96.78% for Sports and only 89.08% for Business.
2. Errors are not spread evenly. In Experiments 1 and 3, the most frequent errors were between Business and Sci/Tech. This can be seen only in per-class metrics and the confusion matrix.
3. The macro average weights every class equally. Therefore, a model cannot get a high score by predicting only the frequent classes well.

Since the AG News test set is balanced, macro recall is equal to accuracy. Therefore, per-class values and macro F1 are needed to compare the classes.

---

## 2. Experiment 1: Lab Transformer

### 2.1 Baseline Model

The given baseline model is the encoder-only Transformer from Lab 10, which was originally built for IMDb sentiment classification. An article is converted to token IDs, and each token becomes a 128-dimensional vector through the embedding and the Transformer encoder. Next, the token vectors are combined into one sentence vector by mean pooling, and a linear layer predicts one of the four classes. Code is structured as follows:

[Code: Experiment/Code/Experiment_1/train_transformer.py, class TransformerClassifier]

The input is processed in the following order (B: batch size, T: number of tokens, T ≤ 128):

1. Token IDs: (B, T)
2. Token embedding (vocabulary 20,000) + learned position embedding (128 positions): (B, T, 128)
3. Transformer encoder (2 layers, 4 attention heads, feed-forward 256, padding masked): (B, T, 128)
4. Mean pooling over non-padding tokens: (B, 128)
5. Linear layer: (B, 4)

Only two parts were changed from the lab code. First, the output layer was changed from 2 classes (IMDb) to 4 classes (AG News). Second, the fixed 5 epochs were replaced by early stopping (the reason is explained in 2.2).

| Configuration | Baseline Setting |
|---|---|
| Tokenizer | Lab regex tokenizer (lowercase, words and punctuation), max length 128 |
| Vocabulary | 20,000 most frequent training tokens |
| Model | Embedding 128, 4 heads, 2 layers, feed-forward 256, dropout 0.1 |
| Pooling / Classifier | Mean over non-padding tokens / Linear 128 → 4 |
| Parameters | 2,841,860 |
| Optimizer | AdamW, learning rate 3e-4, cross-entropy loss |
| Batch size / Gradient clipping | 32 / 1.0 |
| Epochs | Max 15, early stopping on validation loss (patience 2), best weights restored |
| Random seed / Device | 42 / CPU |

### 2.2 Approach

My approach: One-factor-at-a-time approach (changing one variable at a time from the baseline while keeping all other settings fixed)

I chose this method because the effect of each modification can be observed separately. In addition, two things were added to make the comparison fair.

First, every model was trained until convergence. With the lab setting (fixed 5 epochs), the validation loss was still decreasing at epoch 5 (0.285 → 0.272), and the model reached 90.98% validation accuracy and 90.89% test accuracy. If models that are not fully trained are compared, the effect of a modification is mixed with the effect of training length. Therefore, early stopping was used instead of a fixed number of epochs.

Second, the baseline was trained with three random seeds (42, 1, 2). Changing only the seed changes the result, so this variation was measured first and used to judge whether a modification has a real effect.

Configuration regarding the data and training remained the same:

1. The same data split was used (Section 1.1).
2. Every setting was trained from a newly initialized model.
3. Every setting was trained for up to 15 epochs with early stopping (patience 2), and the weights with the lowest validation loss were restored.
4. A random seed of 42 was used, except for the two seed runs.

These settings were tested:

| Group | Setting | Change from the baseline | Motivation |
|---|---|---|---|
| A. Text cleaning | clean | Remove HTML tags and entities (#39;, &quot;, &lt;b&gt;, ...) before tokenization | Noise is 5.6% of all tokens |
| B. Vocabulary size | vocab_10k, vocab_30k, vocab_50k | Vocabulary 10k / 30k / 50k | Rare words such as company and product names become unknown tokens at 20k |
| C. Pooling | pool_max | Max over non-padding tokens | Mean pooling weighs every token equally |
| | pool_cls | Add a [CLS] token at the front and use its output | |
| | pool_attn | Learned attention pooling: one score per token by Linear(128 → 1), softmax-weighted sum (+129 parameters) | |
| D. Combination | pool_attn_vocab50k | Best of C + best of B | Check whether the two gains add up |

The following rules were used to judge the results:

1. Effect: A modification was considered effective only if both its validation and test accuracy were outside the baseline seed range.
2. Final selection: The final setting was chosen by validation accuracy. If the gap to the best setting was smaller than the largest gap between baseline seeds (16 of 12,000 validation articles), the two settings were treated as equal, and the one with fewer parameters was chosen.

### 2.3 Experiment Results

| Setting | Parameters | Val acc | Test acc | Test macro F1 | Effective |
|---|---:|---:|---:|---:|---|
| baseline (seed 42) | 2.84M | 91.53 | 91.71 | 91.69 | – |
| baseline (seed 1) | 2.84M | 91.40 | 90.93 | 90.91 | – |
| baseline (seed 2) | 2.84M | 91.47 | 91.47 | 91.49 | – |
| baseline (3-seed mean) | 2.84M | 91.47 | 91.37 | 91.36 | – |
| clean | 2.84M | 91.33 | 91.26 | 91.24 | No |
| vocab_10k | 1.56M | 91.67 | 91.51 | 91.49 | No |
| vocab_30k | 4.12M | 91.59 | 91.63 | 91.61 | No |
| vocab_50k | 6.68M | 92.03 | 92.00 | 91.98 | Yes |
| pool_max | 2.84M | 91.74 | 91.63 | 91.61 | No |
| pool_cls | 2.84M | 91.55 | 91.87 | 91.85 | Yes (weak) |
| pool_attn | 2.84M | 91.90 | 92.08 | 92.06 | Yes |
| pool_attn_vocab50k | 6.68M | 91.60 | 91.68 | 91.67 | No |

[Figure 1: Experiment/Results/Experiment_1/Figure/comparison_accuracy.png]
Figure 1. Validation and test accuracy of each setting. The grey band is the baseline seed range (validation 91.40–91.53%, test 90.93–91.71%).

Changing only the random seed changed the test accuracy by up to 0.78%p. This is about the same size as the effects of the modifications (up to +0.71%p). Since seed 42 gave the highest result of the three seeds, the 3-seed mean was used as the baseline for comparison.

Text cleaning (A): Text cleaning did not improve the result. Its validation accuracy was even lower than the seed range. A possible reason is that the noise is not random. For example, HTML tags appear in 7.5% of Business articles but only in 2.1% of Sports articles, so removing them may also remove a small clue about the class.

Vocabulary size (B): Only the 50k vocabulary was outside the seed range on both validation and test. The 10k and 30k vocabularies were higher on validation, but their test accuracy was inside the seed range. Therefore, accuracy did not increase steadily with vocabulary size. The 50k vocabulary also increased the number of parameters by 2.4 times, because most parameters of this model are in the embedding table.

Pooling (C): Attention pooling gave the largest improvement in this group, and both values were outside the seed range. By the rule, CLS pooling was also effective, but its validation accuracy was only 2 articles (0.02%p) above the seed range, so this evidence is weak. Max pooling was higher on validation, but its test accuracy was inside the seed range.

Combination (D): The combination of the two effective modifications was lower than either modification alone, and its test accuracy was inside the seed range. The two gains did not add up.

[Figure 2: Experiment/Results/Experiment_1/Figure/comparison_f1_delta.png]
Figure 2. Change in per-class test F1 compared with the baseline (3-seed mean).

In summary, attention pooling and the 50k vocabulary were the two modifications whose effects were clearly larger than the seed noise. For both, the largest F1 gains were in Business and Sci/Tech (Figure 2), which are the two most confused classes.

### 2.4 Final Model

The final setting was selected with the rule in 2.2. The 50k vocabulary achieved the highest validation accuracy, but its gap to attention pooling was only 15 of 12,000 articles. This is smaller than the largest gap between baseline seeds (16 articles), so the two settings were treated as equal.

| Setting | Val acc | Correct (of 12,000) | Parameters | Test acc |
|---|---:|---:|---:|---:|
| vocab_50k | 92.03 | 11,043 | 6,681,860 | 92.00 |
| pool_attn | 91.90 | 11,028 | 2,841,989 | 92.08 |

Although the 50k vocabulary achieves a slightly higher validation accuracy, it uses 2.4 times as many parameters. Therefore, attention pooling (pool_attn) was selected as the final model. The final model uses the baseline configuration in 2.1, except for the pooling.

Per-class test results of the baseline (seed 42) and the final model:

| Class | Baseline Precision | Baseline Recall | Baseline F1 | Final Precision | Final Recall | Final F1 |
|---|---:|---:|---:|---:|---:|---:|
| World | 91.71 | 93.16 | 92.43 | 93.42 | 91.21 | 92.30 |
| Sports | 96.21 | 97.47 | 96.84 | 95.40 | 98.21 | 96.78 |
| Business | 87.36 | 89.16 | 88.25 | 89.48 | 88.68 | 89.08 |
| Sci/Tech | 91.58 | 87.05 | 89.26 | 89.93 | 90.21 | 90.07 |
| Macro avg | 91.72 | 91.71 | 91.69 | 92.06 | 92.08 | 92.06 |
| Accuracy | | | 91.71 | | | 92.08 |

The final model improved test accuracy from 91.71% to 92.08%, which is +0.71%p over the 3-seed mean. Since seed 42 was the best of the three baseline seeds, this comparison is conservative. Most of the improvement came from Business (F1 88.25 → 89.08) and Sci/Tech (F1 89.26 → 90.07), and Sci/Tech recall increased the most (87.05 → 90.21). Not every value improved: World recall decreased from 93.16% to 91.21%.

Training log of the final model:

| Epoch | Train loss | Train acc | Val loss | Val acc |
|---:|---:|---:|---:|---:|
| 1 | 0.6329 | 75.54 | 0.4082 | 86.28 |
| 2 | 0.3684 | 86.99 | 0.3391 | 88.50 |
| 3 | 0.2987 | 89.59 | 0.2939 | 89.86 |
| 4 | 0.2575 | 91.09 | 0.2762 | 90.45 |
| 5 | 0.2284 | 92.11 | 0.2690 | 91.10 |
| 6 | 0.2049 | 92.90 | 0.2658 | 91.33 |
| 7 | 0.1850 | 93.64 | 0.2735 | 91.72 |
| 8 | 0.1709 | 94.09 | 0.2501 | 91.90 |
| 9 | 0.1581 | 94.62 | 0.2569 | 91.90 |
| 10 | 0.1453 | 95.01 | 0.2753 | 91.79 |

The validation loss was lowest at epoch 8, and training stopped at epoch 10 by early stopping. The weights of epoch 8 were restored. After epoch 8, the training loss kept decreasing while the validation loss increased, which shows the start of overfitting.

[Figure 3: Experiment/Results/Experiment_1/Figure/pool_attn_curve.png]
Figure 3. Learning curve of the final model (pool_attn).

[Figure 4: Experiment/Results/Experiment_1/Figure/pool_attn_confusion.png]
Figure 4. Test confusion matrix of the final model (pool_attn).

The total number of test errors decreased from 630 to 602. The most frequent errors were still between Business and Sci/Tech, but their number decreased from 275 to 250 (Business → Sci/Tech 134, Sci/Tech → Business 116).

Attention pooling probably helped because it does not mix every token with the same weight. It can give more weight to words that separate the classes, such as company names and technical terms, with only 129 extra parameters. On the other hand, the reason why the combination with the 50k vocabulary did not add up could not be identified in this experiment. One possibility is that part of each single effect came from seed luck, since each modification was trained with one seed. Another possibility is that attention gives large weights to the embeddings of rare words, which are learned from only a few examples.

---

## 3. Experiment 2: BERT-large without Training

### 3.1 Method: Cloze-Style Prompting (PET)

Following PET (Schick and Schütze, EACL 2021), the classification problem was changed into a fill-in-the-blank problem. An article x is put into a sentence pattern P with one [MASK], and the masked language model of bert-large-uncased predicts the probability of each word at the [MASK] position. The weights of the model were not changed. Each class c has a list of words V_c (verbalizer), and the class score is the average probability of its words:

```
s(c)=1/|V_c| ∑_(w∈V_c)▒p("[MASK]"=w∣P(x))
```

The class with the highest score is the prediction. However, BERT prefers some words in each pattern regardless of the article. To remove this preference, content-free calibration (Zhao et al., ICML 2021) was used. The four class scores are first normalized to sum to 1, and each class score is divided by its average score on two content-free inputs ("N/A" and an empty string):

```
s_cal (c)=s(c∣x)/(1/2 ∑_(x'∈{"N/A",""})▒s(c∣x') )
```

When several patterns are used, the calibrated scores of the patterns are averaged before choosing the class.

| ID | Pattern | Source |
|---|---|---|
| P1 | [MASK] : x | PET, adapted |
| P2 | [MASK] - x | PET, adapted |
| P3 | x ( [MASK] ) | PET, adapted |
| P4 | [MASK] News : x | PET, adapted |
| P5 | [ Category : [MASK] ] x | PET, adapted |
| P6 | x This news is about [MASK] . | Example in the assignment |

PET uses the title and the body of an article separately, but here the whole text was used as x.

| Class | 1 word | 4 words | 8 words (adds to 4 words) |
|---|---|---|---|
| World | world | world, politics, international, government | global, war, foreign, military |
| Sports | sports | sports, sport, game, football | games, baseball, athletics, soccer |
| Business | business | business, economy, finance, market | money, economic, financial, company |
| Sci/Tech | tech | tech, technology, science, computer | internet, software, computing, space |

The 1-word verbalizer is the one used in PET. The other words were chosen by hand from the class name, its synonyms, and typical subtopics. Every word is a single token in the BERT vocabulary.

Configuration regarding the scoring remained the same:

1. The [MASK] probabilities of all 32 candidate words were computed once for every pattern and saved (for both raw and cleaned text). After that, the method was selected using only the saved scores, without running BERT again.
2. The article was cut to 120 WordPiece tokens, so that the full input with the pattern is about 128 tokens.
3. For development, 2,000 validation articles (500 per class) were used. BERT-large on CPU took about 0.15 seconds per article and pattern, and 4.8 hours for all 115,200 inputs. The full test set (7,600 articles) was used.

### 3.2 Method Development

The method was built step by step. Each step keeps the choices of the previous steps and changes only one choice. Options were compared only on validation accuracy. In steps 2–4, the best pattern was selected again for each option.

| Step | Options compared (val acc) | Chosen | Val acc | Test acc |
|---|---|---|---:|---:|
| 1. Pattern | P1 56.20, P2 51.45, P3 39.45, P4 44.75, P5 49.35, P6 26.95 | P1 | 56.20 | 56.28 |
| 2. Verbalizer | 1 word 56.20, 4 words 69.35, 8 words 73.90 | 8 words (P1) | 73.90 | 74.96 |
| 3. Calibration | none 73.90, content-free 79.15, validation mean 77.60 | content-free (P6) | 79.15 | 78.87 |
| 4. Text | raw 79.15, cleaned 78.95 | raw (P6) | 79.15 | 78.87 |
| 5. Pattern ensemble | top 1 79.15, top 3 80.35, all 6 77.70 | top 3 (P6, P5, P4) | 80.35 | 80.91 |

The results of each step are as follows:

1. Pattern: P1 was the best (56.20%). P6, the example in the assignment, gave only 26.95%, which is close to chance.
2. Verbalizer: This step gave the largest gain (+17.70%p). A single word such as "tech" may be a word that BERT rarely puts at that position. The average probability of several words reduces this bias.
3. Calibration: This step gave the second largest gain (+5.25%p). P6 with 8 words improved from 56.30% to 79.15% after calibration, and it became the best single pattern. Calibration with the mean score of the validation articles (77.60%) was also better than no calibration, but lower than content-free calibration.
4. Text: Cleaned text gave 78.95%, which is slightly lower, so the raw text was kept. This is the same direction as the text cleaning result in Experiment 1.
5. Pattern ensemble: The average of the top three patterns gave a further +1.20%p. Using all six patterns was worse (77.70%), because weak patterns were mixed in.

[Figure 5: Experiment/Results/Experiment_2/Figure/exp2_steps.png]
Figure 5. Validation and test accuracy after each development step. The dashed line is chance (25%).

[Figure 6: Experiment/Results/Experiment_2/Figure/exp2_grid.png]
Figure 6. Validation accuracy of each pattern with each verbalizer and calibration (raw text).

### 3.3 Results

Final method: raw text + 8-word verbalizer + content-free calibration + average of P6, P5, and P4.

Test results of the final method:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| World | 72.42 | 91.89 | 81.00 |
| Sports | 92.54 | 86.89 | 89.63 |
| Business | 76.12 | 76.00 | 76.06 |
| Sci/Tech | 86.74 | 68.84 | 76.76 |
| Macro avg | 81.96 | 80.91 | 80.86 |
| Accuracy | | | 80.91 |

[Figure 7: Experiment/Results/Experiment_2/Figure/exp2_confusion.png]
Figure 7. Test confusion matrix of the final zero-shot method.

Without any training, the method reached 80.91% accuracy, which is far above chance (25%). However, it is 11–14%p lower than the trained models in Experiments 1 and 3. The validation and test accuracy stayed within about 1%p at every step, so the choices made on the 2,000-article validation subset also held on the full test set.

The errors were different from those of the trained models. World had a high recall (91.89%) but a low precision (72.42%), which means that many articles of other classes were predicted as World (Business → World 274, Sci/Tech → World 233). This is possibly because words such as "global" and "international" also fit business and technology news. Sci/Tech had the lowest recall (68.84%), and its most frequent error was Sci/Tech → Business (292).

There are some limitations. The verbalizer words were chosen by hand, and a method that finds the words automatically from data was not tried. The development set had only 2,000 articles, so differences smaller than about 1%p may be noise. In addition, the greedy step-by-step selection does not guarantee the best combination. For example, P1 was chosen in step 1, but P6 became the best pattern after calibration.

---

## 4. Experiment 3: Fine-tuned BERT

### 4.1 Model and Training Configuration

The pretrained bert-base-uncased model was fine-tuned on AG News, and all of its weights were trained. BERT-base was used instead of BERT-large, so that each setting could be trained in about 23 minutes on a Google Colab T4 GPU. All 108,000 training articles were used.

| Configuration | Setting |
|---|---|
| Pretrained model | bert-base-uncased (all weights fine-tuned) |
| Tokenizer | BERT WordPiece, max length 128, raw text |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01 (none on bias and LayerNorm) |
| Learning-rate schedule | Linear warmup (6% of steps) + linear decay |
| Batch size | 32 |
| Epochs | 2 (weights with the lowest validation loss are kept) |
| Dropout before the head | 0.1 |
| Gradient clipping | 1.0 |
| Precision | fp16 mixed precision |
| Random seed / Hardware | 42 / Colab Tesla T4 |

### 4.2 Approach: Pooling and Classification Head

My approach: One-factor-at-a-time approach (changing one variable at a time from the baseline while keeping all other settings fixed)

The baseline (cls_linear) uses the [CLS] vector and one linear layer, which is the standard classification method of BERT (Devlin et al., NAACL 2019). From this baseline, only the pooling or only the classification head was changed:

| Setting | Pooling | Classification head | Parameters | Purpose |
|---|---|---|---:|---|
| cls_linear (baseline) | [CLS] vector | Linear 768 → 4 | 108.89M | Baseline |
| mean_linear | Mean of non-padding tokens | Linear 768 → 4 | 108.89M | Effect of pooling |
| cls_mlp | [CLS] vector | MLP 768 → 256 → 4 | 109.09M | Effect of an extra module |

The MLP head consists of Dropout → Linear(768 → 256) → GELU → Dropout → Linear(256 → 4).

Configuration regarding the training remained the same:

1. Every setting used the hyperparameters in Section 4.1.
2. Every setting used the same seed (42), so the order of the training data was the same.
3. The final setting was chosen by validation accuracy. If two settings were equal, the simpler one was chosen (the same rule as in Experiment 1).

### 4.3 Results

| Setting | Val acc | Test acc | Test macro F1 | Best val loss | Test loss |
|---|---:|---:|---:|---:|---:|
| cls_linear | 94.63 | 94.58 | 94.58 | 0.1704 | 0.1754 |
| mean_linear | 94.58 | 94.55 | 94.56 | 0.1673 | 0.1714 |
| cls_mlp | 94.63 | 94.43 | 94.44 | 0.1711 | 0.1783 |

Training log:

| Setting | Epoch | Train loss | Train acc | Val loss | Val acc |
|---|---:|---:|---:|---:|---:|
| cls_linear | 1 | 0.2446 | 91.29 | 0.1711 | 94.37 |
| | 2 | 0.1233 | 95.92 | 0.1704 | 94.63 |
| mean_linear | 1 | 0.2469 | 91.28 | 0.1767 | 94.07 |
| | 2 | 0.1239 | 95.91 | 0.1673 | 94.58 |
| cls_mlp | 1 | 0.2610 | 91.33 | 0.1780 | 93.88 |
| | 2 | 0.1296 | 95.87 | 0.1711 | 94.63 |

The three settings differed by less than 0.15%p in test accuracy. This is much smaller than the seed noise measured in Experiment 1 (up to 0.78%p), so it cannot be considered a real difference. Pretrained BERT already produces strong sentence representations, so the pooling and the head on top of it made almost no difference. mean_linear had the lowest validation and test loss, which means its probabilities were slightly better calibrated, but its accuracy was not higher. cls_mlp added 0.2M parameters but gave no gain, and it was the lowest after the first epoch (93.88%).

In all settings, the validation loss was lowest at the last epoch (epoch 2), so the model was still improving slightly. However, the improvement was small (cls_linear: 0.1711 → 0.1704), while the training loss decreased by half. Whether more epochs would improve the result or cause overfitting was not tested.

cls_linear and cls_mlp had the same validation accuracy (94.63%), so the simpler cls_linear was selected as the final model.

Test results of the final model (cls_linear):

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| World | 96.28 | 95.47 | 95.88 |
| Sports | 98.84 | 98.63 | 98.74 |
| Business | 92.53 | 90.68 | 91.60 |
| Sci/Tech | 90.76 | 93.53 | 92.12 |
| Macro avg | 94.60 | 94.58 | 94.58 |
| Accuracy | | | 94.58 |

[Figure 8: Experiment/Results/Experiment_3/Figure/cls_linear_confusion.png]
Figure 8. Test confusion matrix of the final model (cls_linear).

As in Experiment 1, the most frequent errors were between Business and Sci/Tech (Business → Sci/Tech 134, Sci/Tech → Business 91), which make up 55% of all 412 errors. Business had the lowest recall (90.68%).

---

## 5. Comparison and Conclusion

### 5.1 Comparison of the Three Approaches

| Approach | Training | Trained parameters | Val acc | Test acc | Test macro F1 |
|---|---|---:|---:|---:|---:|
| Exp 1: lab Transformer (pool_attn) | From scratch | 2.84M | 91.90 | 92.08 | 92.06 |
| Exp 2: BERT-large, cloze prompting | None | 0 | 80.35 | 80.91 | 80.86 |
| Exp 3: fine-tuned BERT-base (cls_linear) | Fine-tuning | 108.89M | 94.63 | 94.58 | 94.58 |

The validation accuracy of Experiment 2 was measured on the 2,000-article subset.

Per-class test F1:

| Class | Exp 1 | Exp 2 | Exp 3 |
|---|---:|---:|---:|
| World | 92.30 | 81.00 | 95.88 |
| Sports | 96.78 | 89.63 | 98.74 |
| Business | 89.08 | 76.06 | 91.60 |
| Sci/Tech | 90.07 | 76.76 | 92.12 |
| Macro F1 | 92.06 | 80.86 | 94.58 |

Three most frequent test errors of each final model (count, % of the true class):

| Approach | 1st | 2nd | 3rd |
|---|---|---|---|
| Exp 1 | Business → Sci/Tech: 134 (7.1%) | Sci/Tech → Business: 116 (6.1%) | World → Business: 71 (3.7%) |
| Exp 2 | Sci/Tech → Business: 292 (15.4%) | Business → World: 274 (14.4%) | Sci/Tech → World: 233 (12.3%) |
| Exp 3 | Business → Sci/Tech: 134 (7.1%) | Sci/Tech → Business: 91 (4.8%) | World → Business, World → Sci/Tech: 39 each (2.1%) |

Fine-tuning a pretrained BERT gave the best result. It was 2.50%p higher than the lab Transformer trained from scratch, and the test error rate decreased from 7.92% to 5.42% (about 32% fewer errors). BERT-large without any training reached 80.91%. This shows that the knowledge learned during pretraining alone can classify news topics to some extent, but training on the task data is still needed for high accuracy.

In every approach, Sports was the easiest class and Business was the hardest. The trained models (Experiments 1 and 3) made the most errors between Business and Sci/Tech, as expected from the data analysis (the two classes have the most similar words). BERT without training made a different type of error: it predicted many articles of other classes as World.

### 5.2 Limitations and Conclusion

There are some limitations in this assignment:

1. Each modification was trained with only one seed, and the effects of the two effective modifications (+0.63%p and +0.71%p) were about the same size as the seed noise (0.78%p). Therefore, the conclusions are valid only within this limitation.
2. Because of the one-factor-at-a-time approach, interactions between variables were checked only once (pool_attn_vocab50k in Experiment 1).
3. Experiment 2 used a 2,000-article validation subset and hand-picked verbalizer words.
4. Experiment 3 used a fixed 2 epochs, one seed, and only BERT-base.

Therefore, the selected settings should be interpreted as the best settings found by this procedure rather than the global optimum. Overall, pretraining was the most important factor in this assignment. Changes in the model structure, such as the vocabulary size, the pooling, and the classification head, changed the accuracy by less than 1%p. On the other hand, starting from a pretrained BERT increased the accuracy by 2.50%p, and even without training, pretrained BERT reached 80.91%.

---

## Appendix A. Hyperparameters of Every Setting

A.1 Experiment 1 (all other hyperparameters are the same as the baseline in Section 2.1)

| Setting | Text | Vocabulary | Pooling | Seed | Parameters | Epochs run | Best epoch |
|---|---|---:|---|---:|---:|---:|---:|
| lab_5epoch (lab setting) | raw | 20,000 | mean | 42 | 2,841,860 | 5 (fixed) | 5 |
| baseline | raw | 20,000 | mean | 42 | 2,841,860 | 9 | 7 |
| baseline_seed1 | raw | 20,000 | mean | 1 | 2,841,860 | 7 | 5 |
| baseline_seed2 | raw | 20,000 | mean | 2 | 2,841,860 | 9 | 7 |
| clean | cleaned | 20,000 | mean | 42 | 2,841,860 | 10 | 8 |
| vocab_10k | raw | 10,000 | mean | 42 | 1,561,860 | 11 | 9 |
| vocab_30k | raw | 30,000 | mean | 42 | 4,121,860 | 9 | 7 |
| vocab_50k | raw | 50,000 | mean | 42 | 6,681,860 | 11 | 9 |
| pool_max | raw | 20,000 | max | 42 | 2,841,860 | 9 | 7 |
| pool_cls | raw | 20,000 | [CLS] | 42 | 2,841,860 | 9 | 7 |
| pool_attn | raw | 20,000 | attention | 42 | 2,841,989 | 10 | 8 |
| pool_attn_vocab50k | raw | 50,000 | attention | 42 | 6,681,989 | 9 | 7 |

A.2 Experiment 2 (no training)

| Item | Final setting | Options tried |
|---|---|---|
| Model | bert-large-uncased (weights unchanged) | – |
| Article length | Max 120 WordPiece tokens | – |
| Pattern | Average of P6, P5, P4 | P1–P6; top 1 / top 3 / all 6 |
| Verbalizer | 8 words per class | 1 / 4 / 8 words |
| Calibration | Content-free ("N/A", empty string) | none / content-free / validation mean |
| Text | raw | raw / cleaned |
| Development data | 2,000 validation articles (500 per class) | – |

A.3 Experiment 3 (all other hyperparameters are the same as in Section 4.1)

| Setting | Pooling | Classification head | Parameters | Best epoch |
|---|---|---|---:|---:|
| cls_linear | [CLS] vector | Linear 768 → 4 | 108,894,724 | 2 |
| mean_linear | Mean of non-padding tokens | Linear 768 → 4 | 108,894,724 | 2 |
| cls_mlp | [CLS] vector | MLP 768 → 256 → 4 (GELU) | 109,089,540 | 2 |
