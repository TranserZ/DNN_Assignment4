# AG News 데이터 분석

- 분석일: 2026-11-28
- 수치 계산: [data_check.py](data_check.py) → 결과 [Data/Analysis/](Analysis/)
- 그래프: [plot_data_check.py](plot_data_check.py) → 결과 [Data/Analysis/Figure/](Analysis/Figure/)
- 별도 표시가 없으면 수치는 **train split(108,000개)** 기준이다.

---

## 0. 핵심 요약

| # | 발견 | 실험에 주는 의미 |
|---|---|---|
| 1 | 4개 클래스가 **완전히 균등**하다 (각 25%) | 전부 한 클래스로 찍으면 25%. accuracy와 macro-F1이 비슷하게 나올 것이다. |
| 2 | 기사가 **짧다**: 수업 토크나이저로 중앙값 45 토큰, 99%가 108 토큰 이하 | `MAX_LEN 128`이면 0.5%만 잘린다. BERT도 `max_length 128`이면 충분하다 (0.8% 잘림). |
| 3 | **잡음이 많다**: 문서의 25%에 `#39;`(깨진 `'`), 11%에 `\`가 있다 | 수업 토크나이저 기준 전체 토큰의 **5.6%가 잡음**이다. → 실험 1 수정안 후보: 잡음 정리 |
| 4 | **출처 태그가 정답 힌트**가 된다: `(Sports Network)`는 100% Sports, `(PC World)`는 100% Sci/Tech | 모델이 내용 대신 출처를 외울 수 있다(shortcut). 다만 가장 흔한 Reuters/AP는 여러 클래스에 섞여 있다. |
| 5 | **Business ↔ Sci/Tech가 가장 헷갈리는 쌍**이다 | 단어 분포 유사도 최고(0.62), 겹치는 단어 최다(261개), 라벨 충돌 49건 중 34건. → 이 두 클래스의 F1이 가장 낮을 것으로 예상된다. |
| 6 | 수업 기본 단어 사전(20k)으로는 validation 기사의 **52.7%에 `<unk>`가 하나 이상** 있다 | → 실험 1 수정안 후보: 사전 크기 조정, subword 토크나이저 |
| 7 | 완전히 같은 중복은 0건이다. 공백·기호를 무시하면 test 중 40개(0.5%)가 train과 겹친다 | 결과에 주는 영향은 무시할 수 있다. |
| 8 | **2004년 무렵 뉴스**다 (iraq, yukos, red sox, ipod 등) | 시대에 특화된 고유명사가 많다. 사전학습된 BERT가 유리할 수 있다. |

---

## 1. 기본 정보

- 출처: HuggingFace `fancyzhx/ag_news`
  - 컬럼: `text`(문자열), `label`(정수)
- 라벨: `0` World, `1` Sports, `2` Business, `3` Sci/Tech
- `text` 형태: **제목 + 요약문**이 공백 하나로 이어붙어 있고, 구분 기호는 없다.
  - 예: `Wall St. Bears Claw Back Into the Black (Reuters) Reuters - Short-sellers, ...`
- 글자 수: 최소 **100** / 중앙값 232 / 최대 1,012
  - 최소값이 정확히 100이라서, 원본 데이터를 만들 때 짧은 기사를 걸러낸 것으로 보인다 (추정).
- 영어 외 문자(non-ASCII): 0건
- 빈 문서: 0건

### 분할 (모든 실험 공통)
- 원본에는 train/test만 있다. **train의 10%를 validation으로** 떼어냈다.
  - 클래스 비율을 유지하는 stratified 방식, `seed=42`
- 저장: `Data/train.csv`, `Data/validation.csv`, `Data/test.csv`
  - 컬럼: `text`, `label`
  - 저장한 뒤 다시 읽어서 원문과 같은지 확인했다.

| 클래스 | train | validation | test |
|---|---:|---:|---:|
| World | 27,000 | 3,000 | 1,900 |
| Sports | 27,000 | 3,000 | 1,900 |
| Business | 27,000 | 3,000 | 1,900 |
| Sci/Tech | 27,000 | 3,000 | 1,900 |
| **합계** | **108,000** | **12,000** | **7,600** |

---

## 2. 길이

용어:
- **수업 토크나이저**: `transformer.py`의 정규식 방식. 소문자로 바꾼 뒤 단어와 구두점을 하나씩 나눈다.
- **BERT 토크나이저**: WordPiece 방식. 단어를 더 작은 조각으로 쪼갤 수 있다. 개수에 `[CLS]`와 `[SEP]`가 포함된다.
- **clean**: 3장의 잡음을 정리한 뒤의 길이

| 측정 (train) | 평균 | 중앙값 | 95% | 99% | 최대 |
|---|---:|---:|---:|---:|---:|
| 글자 수 | 236.6 | 232 | 343 | 465 | 1,012 |
| 수업 토크나이저 | 47.3 | 45 | 74 | 108 | 314 |
| 수업 토크나이저 (clean) | 44.7 | 44 | 64 | 87 | 211 |
| BERT 토크나이저 | 53.2 | 51 | 82 | 124 | 379 |
| BERT 토크나이저 (clean) | 50.2 | 49 | 72 | 96 | 232 |

**최대 길이를 정했을 때 잘리는 기사 비율 (train)**

| 최대 길이 | 32 | 48 | 64 | 96 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| 수업 토크나이저 | 87.9% | 38.2% | 8.7% | 2.1% | **0.5%** | - |
| BERT 토크나이저 | - | - | 15.3% | 3.0% | **0.8%** | 0.05% |

- validation과 test의 길이 분포도 train과 거의 같다 (중앙값 45, 95% 지점 71~74).
- **클래스별 차이**: 중앙값은 비슷하다 (44~46). 대신 **Business와 Sci/Tech는 긴 꼬리가 있다.**
  - Business 99% 지점: 127 → clean 후 **73**
  - Sci/Tech 99% 지점: 120 → clean 후 102
  - 긴 꼬리의 상당 부분이 기사 내용이 아니라 **잡음(HTML 링크 등)** 때문이라는 뜻이다.

![length histogram](Analysis/Figure/data_length_hist.png)
![length by class](Analysis/Figure/data_length_by_class.png)

---

## 3. 잡음

원본 텍스트에 웹 크롤링 흔적이 많이 남아 있다.

| 잡음 | 원래 뜻 | 예시 |
|---|---|---|
| `#39;` | `'` (작은따옴표) | `Japan #39;s world champion` |
| `quot;` | `"` (큰따옴표) | |
| `#36;` | `$` | ` #36;46\a barrel` |
| `&lt;...&gt;` | HTML 태그 (주로 주식 시세 링크) | `&lt;A HREF="http://www.investor.reuters.com/..."&gt;HAL.N&lt;/A&gt;` |
| `\` | 원래 줄바꿈 자리, 또는 `\$` 이스케이프 | `dwindling\band`, `\$7.1 billion` |
| `AT T`, `AT amp;T` | `AT&T`에서 `&`가 깨진 것 | |
| 끝의 `...` | 요약문이 중간에 잘림 | |

**잡음이 들어 있는 문서 비율 (%)**

| 잡음 | World | Sports | Business | Sci/Tech | 전체 |
|---|---:|---:|---:|---:|---:|
| `#39;` | 19.7 | 32.2 | 27.2 | 20.0 | **24.8** |
| `quot;` | 4.2 | 3.8 | 3.4 | 4.4 | 4.0 |
| `#36;` | 0.5 | 0.3 | 1.0 | 1.3 | 0.8 |
| `&lt;...&gt;` HTML 태그 | 3.2 | 2.1 | 7.5 | 4.7 | 4.4 |
| 기타 `#숫자;` | 0.7 | 0.7 | 0.1 | 1.1 | 0.6 |
| `\` | 5.7 | 3.0 | **22.1** | 12.9 | **10.9** |
| `http`, `www` | 0.0 | 0.0 | **5.1** | 1.0 | 1.5 |
| 끝이 `...` | 6.8 | 2.1 | 0.9 | 3.6 | 3.3 |

**토크나이저에 주는 영향**
- 수업 토크나이저는 `#39;`를 **`#`, `39`, `;` 토큰 3개**로 쪼갠다. BERT 토크나이저도 똑같이 3개로 쪼갠다.
- train 전체에서 가장 흔한 토큰 순위를 보면 잡음 토큰이 상위권에 있다.
  - `;` 9위 (78,874회), `#` 14위 (42,559회), `39` 15위 (40,054회), `\` 20위 (24,378회)
- 잡음을 정리하면 전체 토큰 수가 **5.6% 줄어든다.**

**클래스와의 관계**
- 잡음 비율이 클래스마다 다르다. 예를 들어 `\`는 Business에서 22%, Sports에서 3%이고, `http`는 Business에만 몰려 있다.
- 따라서 잡음 자체가 "Business일 가능성이 높다"는 **가짜 단서**가 될 수 있다.

**정리 함수**: `data_check.py`의 `clean()`
- HTML 태그는 지운다.
- `#39;` → `'`, `quot;` → `"`, `#36;` → `$`, `amp;` → `&`로 되돌린다.
- 나머지 `#숫자;`와 `\`는 지운다.
- 연속된 공백은 하나로 합친다.

> 실험 1의 수정안 후보: **원문 vs clean** ablation

---

## 4. 출처 태그 (괄호 표기)

- train 문서의 **29.8%**에 `(Reuters)`, `(AP)` 같은 괄호 표기가 있다.
- 괄호 표기는 대부분 언론사 출처이고, 일부는 `(Update1)` 같은 업데이트 표기나 주식 종목 코드다.
- 출처마다 다루는 분야가 달라서 **클래스를 거의 알려주는 태그**가 있다.

| 태그 | 문서 수 | 가장 많은 클래스 | 비율 |
|---|---:|---|---:|
| Reuters | 11,516 | Business | 43.4% |
| AP | 7,475 | Sports | 37.4% |
| AFP | 2,267 | World | 72.2% |
| Sports Network | 1,112 | Sports | **100%** |
| CP | 557 | World | 51.2% |
| CBS.MW | 431 | Business | 93.7% |
| Canadian Press | 399 | World | **100%** |
| Ticker | 252 | Sports | **100%** |
| NewsFactor | 237 | Sci/Tech | 98.3% |
| Dow Jones | 191 | Business | 93.2% |
| washingtonpost.com | 182 | Sci/Tech | 90.7% |
| PC World | 170 | Sci/Tech | **100%** |
| SPACE.com | 134 | Sci/Tech | **100%** |
| Ziff Davis | 133 | Sci/Tech | **100%** |
| InfoWorld | 96 | Sci/Tech | **100%** |

![source tags](Analysis/Figure/data_source_tags.png)

**태그만으로 맞히면 얼마나 맞을까 (validation, 모델 없이 규칙만 사용)**

| 규칙 | 규칙에 쓴 태그 수 | 규칙이 적용되는 문서 | 그 문서들의 정확도 |
|---|---:|---:|---:|
| train에서 30번 이상 나온 태그 → 그 태그의 최다 클래스로 예측 | 53 | 24.7% | 53.5% |
| 그중 한 클래스 비율이 90% 이상인 태그만 사용 | 27 | **3.6%** | **98.6%** |

- 흔한 태그(Reuters, AP)는 여러 클래스에 섞여 있어서 힌트가 약하다.
- 반대로 "순수한" 태그는 붙은 문서가 적지만(3.6%) 거의 100% 맞는다.
- test도 같은 출처에서 왔으므로 반칙은 아니다. 다만 모델이 **내용 대신 출처를 외울 수 있다**는 점은 보고서에서 언급할 만하다.

---

## 5. 단어 사전 (수업 코드 방식)

- 수업 코드의 사전 만드는 방식: train에서 많이 나온 순서대로 단어를 고르고, `<pad>`, `<unk>` 자리 2개를 포함해 `VOCAB_LIMIT`개를 채운다.
- train에 나온 단어 종류: **62,745개**
  - 그중 **32.4%는 딱 1번만** 나온 단어다.

| 사전 크기 | `<unk>` 토큰 비율 (validation) | `<unk>`가 1개 이상 있는 기사 (validation) | (참고) train 기사 |
|---:|---:|---:|---:|
| 2,000 | 20.1% | 99.9% | 99.9% |
| 5,000 | 10.4% | 96.5% | 96.4% |
| 10,000 | 5.3% | 81.8% | 80.9% |
| **20,000 (수업 기본값)** | **2.3%** | **52.7%** | 48.8% |
| 30,000 | 1.3% | 35.2% | 28.6% |
| 50,000 | 0.7% | 20.4% | 8.9% |
| 전부 (62,747) | 0.5% | 15.0% | 0% |

- test도 validation과 거의 같다. 예: 20k일 때 test `<unk>` 토큰 2.3%, `<unk>`가 있는 기사 52.8%
- **사전을 아무리 키워도** validation 기사의 15%에는 train에 없던 단어가 나온다.
  - 이런 단어는 대부분 고유명사나 숫자다.
- BERT의 WordPiece 토크나이저는 처음 보는 단어도 조각으로 쪼개서 표현하므로 `[UNK]` 비율이 **0%**다.

![vocab coverage](Analysis/Figure/data_vocab_coverage.png)

> 실험 1의 수정안 후보: 사전 크기(20k → 30k/50k) 또는 **subword 토크나이저**(BERT 토크나이저만 빌려 쓰기)

---

## 6. 클래스별 단어와 헷갈리는 클래스

분석 기준:
- 잡음을 정리한 텍스트를 쓴다.
- 불용어(the, of 같은 흔한 단어)와 1글자 단어는 뺀다.
- **문서 100개 이상에 나온 단어 3,888개**만 본다.
- "비율" = 그 단어가 나온 문서 중 해당 클래스 문서의 비율

### 6-1. 클래스 대표 단어 (비율 90% 이상, 문서 수 상위 10개)

| World | Sports | Business | Sci/Tech |
|---|---|---|---|
| iraq (92%) | league (95%) | crude (91%) | space (92%) |
| minister (90%) | cup (97%) | quarterly (91%) | users (93%) |
| killed (94%) | sports (93%) | bankruptcy (92%) | windows (92%) |
| prime (91%) | coach (98%) | securities (93%) | apple (92%) |
| iraqi (97%) | football (91%) | mw (94%) | nasa (99%) |
| military (93%) | championship (97%) | futures (92%) | linux (97%) |
| baghdad (99%) | sox (95%) | yukos (91%) | server (95%) |
| palestinian (99.5%) | champion (92%) | mortgage (97%) | desktop (95%) |
| troops (97%) | scored (97%) | inflation (91%) | ipod (93%) |
| nuclear (94%) | champions (96%) | opec (96%) | spam (95%) |

- 상위 10개 단어가 나온 문서 수:
  - World 1,155~3,531
  - Sports 868~2,186
  - Sci/Tech 455~1,458
  - **Business 243~850**
- 즉 **Business만의 확실한 단어가 가장 적고 드물다.**
- `mw`는 출처 `CBS.MW`에서 나온 단어다. 출처 태그가 단어 수준에서도 단서가 된다는 뜻이다.
- yukos(2004년 러시아 석유회사 사태), sox(2004년 Red Sox 우승), ipod 등 **그 시기 사건**의 단어가 많다.

![top words](Analysis/Figure/data_top_words.png)

### 6-2. 클래스끼리 얼마나 비슷한가

**단어 분포 cosine similarity**: 클래스별 단어 빈도 벡터 사이의 유사도. 1에 가까울수록 같은 단어를 많이 쓴다.

|  | World | Sports | Business | Sci/Tech |
|---|---:|---:|---:|---:|
| World | - | 0.44 | 0.53 | 0.46 |
| Sports | 0.44 | - | 0.38 | 0.42 |
| Business | 0.53 | 0.38 | - | **0.62** |
| Sci/Tech | 0.46 | 0.42 | **0.62** | - |

**두 클래스에 30% 이상씩 걸친 단어 수** (3,888개 중)

| 쌍 | 단어 수 | 예시 |
|---|---:|---|
| **Business - Sci/Tech** | **261** | company, corp, market, business, maker, companies, research, industry, services, data |
| World - Business | 159 | said, reuters, government, european, china, court, union |
| World - Sports | 126 | ap, sunday, saturday, american, national |
| World - Sci/Tech | 120 | security, agency, program, power |
| Sports - Sci/Tech | 102 | open, player, san, francisco |
| Sports - Business | 69 | record, loss, rally, competition |

![class similarity](Analysis/Figure/data_class_similarity.png)

### 6-3. 라벨이 서로 다른 같은 기사 (라벨 잡음)
- 공백, 기호, 대소문자를 무시하면 같은 기사인데 **라벨이 다른 경우가 49그룹** 있다.

| 충돌한 클래스 쌍 | 그룹 수 |
|---|---:|
| **Business - Sci/Tech** | **34** |
| World - Business | 8 |
| World - Sci/Tech | 4 |
| World - Sports | 3 |

- 예시:
  - Amazon의 중국 온라인 서점 Joyo.com 인수 기사가 Business에도, Sci/Tech에도 있다.
  - AT&T 감원 기사가 Business에도, Sci/Tech에도 있다.
- **IT 기업의 경영 뉴스**는 사람이 라벨을 붙여도 둘 중 어디인지 애매하다.

> **예상**: Business와 Sci/Tech의 precision/recall이 가장 낮고, confusion matrix에서 이 두 클래스 사이의 오류가 가장 많을 것이다. 반대로 Sports는 가장 쉬울 것이다 (다른 클래스와의 유사도가 0.38~0.44로 가장 낮음).
> 보고서의 "왜 다중 클래스는 클래스별로 평가하나" 항목에 좋은 근거가 된다. accuracy 하나로는 이런 클래스별 차이가 보이지 않는다.

---

## 7. 중복과 누수

**누수(leakage)**: test 데이터가 train에 섞여 있어서 성능이 실제보다 좋게 나오는 문제

| 확인 항목 | 완전히 같은 문장 | 공백·기호·대소문자 무시 |
|---|---:|---:|
| train 안의 중복 (추가 사본 수) | 0 | 306 (0.3%) |
| 그중 라벨이 다른 그룹 | 0 | 49 |
| validation 중 train과 겹치는 기사 | 0 | 71 (0.6%) |
| test 중 train과 겹치는 기사 | 0 | 40 (0.5%), 그중 라벨까지 같은 것 36 |
| test 안의 중복 | 0 | 1 |

- "공백·기호 무시" 중복은 대부분 **같은 기사의 다른 버전**이다. 대소문자가 다르거나, `--`와 `-`가 다르거나, HTML 태그가 있고 없는 차이 정도다.
- test의 0.5%만 겹치므로 성능에 주는 영향은 최대 0.5%p 정도로 **무시할 수 있다.** 따라서 따로 제거하지 않는다.

---

## 8. BERT 관련 (실험 2, 3 준비)

- `bert-large-uncased`와 `bert-base-uncased`는 **같은 단어 사전**을 쓴다 (30,522개, 직접 확인).
- 원문 기준 `[UNK]` 비율: **0%**
- 길이: 중앙값 51, `max_length 128`이면 0.8%만 잘린다.
  - clean 후에는 99% 지점이 96이다.
- 잡음 영향: BERT도 `#39;`를 `#`, `39`, `;`로 쪼갠다. 사전학습 때 거의 보지 못한 패턴이라 clean이 도움이 될 수 있다.
- **실험 2의 verbalizer 후보**: 아래 단어는 모두 BERT 사전에 **토큰 하나**로 들어 있다.
  - verbalizer: 클래스마다 대응시키는 단어
  - 토큰 하나여야 하는 이유: `[MASK]` 하나의 확률로 바로 비교할 수 있다.
  - World: world, politics, international, global, war, government
  - Sports: sports, sport, game, football, athletics
  - Business: business, economy, finance, money, market, company
  - Sci/Tech: technology, science, tech, computer, internet, software, computing
- 6-2에서 본 것처럼 "company", "market"은 Business와 Sci/Tech에 함께 많이 나온다. verbalizer로 고를 때 주의해야 한다.

---

## 9. 결정 사항과 실험 반영

| 항목 | 결정 | 근거 |
|---|---|---|
| validation | train의 10%, stratified, seed 42 → `Data/*.csv`를 모든 실험이 공유 | 공정한 비교. test는 최종 평가에만 쓴다. |
| 실험 1 baseline | 수업 설정 그대로 (`MAX_LEN 128`, `VOCAB_LIMIT 20,000`, 원문 사용) | 128에서 0.5%만 잘리므로 바꿀 이유가 없다. baseline은 수업 모델과 같아야 한다. |
| 실험 1 수정안 후보 | ① 잡음 정리(clean) ② 사전 크기 / subword 토크나이저 ③ pooling | 3장, 5장의 수치 |
| 실험 2 | 위 verbalizer 후보 중에서 고른다. 고르는 기준은 **validation** | test로 고르면 반칙이다. |
| 실험 3 | `max_length 128` | 0.8%만 잘린다. |
| 평가 | 클래스별 P/R/F1 + accuracy + confusion matrix | Business ↔ Sci/Tech 혼동 확인 (6장) |
