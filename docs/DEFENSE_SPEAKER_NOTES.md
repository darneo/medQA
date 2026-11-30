# Defense speaker notes: slide by slide

The slide numbers follow the PDF in Overleaf project (5) (`slides/main.tex`). For each slide you get:

- **Say** — what to say in English, 2–5 sentences. Learn it close to the text.
- **Пояснение** — what is going on, in Russian, so that you understand it yourself.
- **Q&A** — questions that are likely here, with short answers.

All 30 slides take about 18–20 minutes, but the defense is 10. Talk only about the **main path** (marked ★), and
keep the other slides for questions.

★ Main path, 10 min: 1 → 2 → 3 → 4 → 6 → 8 → 9 → 11 → 13 → 14 → 19 → 22 → 24 (demo) → 25.

The metric glossary is at the end of the file (section «Словарь метрик»).

---

## Slide 1 ★ — Title

**Say:** "Good morning. Our project is medQA: a medical question-answering assistant for English, Russian and Kazakh.
We fine-tuned a 4-billion-parameter language model so that it runs on a single 8 GB GPU."

**Пояснение:** Назови себя. Ссылка на GitHub есть на слайде, и её по требованиям нужно было заранее отправить в
группу.

---

## Slide 2 ★ — The task (1 min)

**Say:** "The task is generative question answering in the consumer-health domain. The input is a health question in
one of three languages; the output is an answer in the same language. The target is the reference answer written by
the US National Institutes of Health. Success means: closer to the reference than the base model on questions the
model has never seen, in all three languages, without losing general medical knowledge. On the right is a real test
example: a Kazakh question about Char syndrome and the answer of our final model, which the judges rated correct."

**Пояснение:**
- Тип задачи — генеративный QA: модель **пишет** ответ, а не выбирает вариант и не ищет готовый текст.
- Зачем это нужно: на казахском мало медицинской информации, а обычные модели пишут на нём плохо.
- Критерии успеха заданы заранее и измеримы. Это требование из методички.

**Q&A:**
- *Why generative and not extractive QA?* — "Users ask free-form questions; there is no context passage to extract
  from. We do have a retrieval baseline (Hopfield-QA, slide 17) for comparison."
- *Who are the users?* — "People looking for general health information, not doctors. It is not a diagnostic tool."

---

## Slide 3 ★ — Dataset (1.5 min)

**Say:** "We use MedQuAD: 14 368 complete question–answer pairs from nine NIH websites, about 5 000 diseases. The
English text is original; Russian and Kazakh are machine translations, so the references contain some translation
noise. With three languages this gives 43 104 training examples. Cleaning was minimal: we dropped rows with an empty
field in any language. We did not use stemming or stop-word removal, because the model works on subword tokens and needs
the raw text."

**Пояснение:**
- В файле было 14 453 строки, 85 неполных выброшено, осталось 14 368.
- Колонка `qtype` в датасете пустая, поэтому тип вопроса (симптомы, лечение и т. д.) мы определяли по шаблону
  английского вопроса (`medqa/data.py: question_type`).
- Графики: слева типы вопросов (больше всего «what is X» и «symptoms»), справа сайты-источники (больше всего GARD и GHR —
  это редкие генетические болезни).
- 594 дубля вопросов: одинаковая формулировка, но разные источники и ответы. Одинаковых ответов 0.

**Q&A:**
- *Why no stemming / stop words?* — "Those are for bag-of-words models. A transformer with a BPE tokenizer uses all
  words, including 'not' and 'no', which matter in medicine."
- *Class imbalance?* — "It is generation, so there are no classes. The analogue is question type; we report results
  per type (slide 12)."
- *License?* — "MedQuAD is public for research; the benchmarks MMedBench and KazMMLU are CC BY-NC and not
  redistributed in the repo."

---

## Slide 4 ★ — Splits and leakage

**Say:** "We split by dataset row before expanding to languages, so the Russian and Kazakh translations of a test
question are never in training. 10 % of rows were held out with seed 42. From them we removed 93 rows whose English
question also appears in training, leaving 1 344 clean rows. The test set is 150 rows per language, 450 questions; the
dev set is the next 100 rows per language and was used only to choose generation settings. 90 test questions are about
diseases that never appear in training."

**Пояснение:**
- **Утечка (leakage)** — это когда тестовый пример или его копия попала в обучение. Тогда метрика нечестно высокая.
- Почему делить по строке: если бы сначала размножили на 3 языка, а потом делили, казахский перевод вопроса мог бы
  оказаться в тесте, а английский оригинал — в обучении. Модель бы «знала» ответ.
- **medbot_old** обучен только на train, поэтому именно на нём меряется честный результат.
- **medbot_new** — это medbot_old, дообученный на отложенных строках (преподаватель разрешил). Он финальная модель,
  но тест он уже видел, поэтому его цифры — «fit», а не обобщение.

**Q&A:**
- *How did you prevent leakage?* — the three points above: split by row, exact-duplicate questions removed, 0 shared
  answers, unseen diseases reported separately.
- *Why not k-fold?* — "One fine-tuning run takes about 7 hours on our GPU; k-fold was not feasible. We use bootstrap
  confidence intervals instead."
- *Did you tune on the test set?* — "No. Generation settings were chosen on dev; the winner was run once on test."

---

## Slide 5 — Preprocessing and tokenization

**Say:** "Each example is rendered with the Qwen3 chat template: a system prompt in the question's language, the user
question, and the assistant answer. Thinking mode is disabled. The tokenizer is byte-level BPE with a 151 000-token
vocabulary; Kazakh words are split into several subwords. Sequences are truncated at 1 024 tokens and padded; the
attention mask marks real tokens with 1 and padding with 0. The labels of the system prompt and the question are set to
−100, so the loss is computed only on the answer tokens."

**Пояснение:**
- **Токенизатор** режет текст на кусочки (токены) и даёт каждому номер (token ID). BPE склеивает частые пары символов в
  токены, поэтому редкие казахские слова распадаются на 3–5 токенов.
- **Attention mask:** когда в батче тексты разной длины, короткие дополняют паддингом. Маска говорит модели «не смотри
  на паддинг».
- **Truncation 1 024:** длиннее модель не видит. 2 048 не влезло в 8 ГБ.
- **−100** — специальная метка в PyTorch: «эту позицию в loss не считать». Модель не учится повторять вопрос, она
  учится только отвечать.
- Постобработка: удаляем `<think>` и заменяем американский номер 911 на 103 / 112 для RU / KK.

**Q&A:**
- *What does your tokenizer do?* — the answer above. Mention token IDs, padding, truncation and the attention mask:
  the guidelines ask exactly this.
- *Why mask the prompt?* — "Otherwise part of the loss is spent on copying the question; we want to learn the answer."

---

## Slide 6 ★ — Architecture (2 min)

**Say:** "The model is Qwen3-4B, a decoder-only transformer: 36 layers, each with RMSNorm, grouped-query self-attention
with rotary position embeddings, and a SwiGLU feed-forward block. The output goes through the language-model head to a
softmax over the vocabulary. The base weights are frozen in 4-bit. We add LoRA adapters to every attention and MLP
projection: the layer output becomes Wx plus alpha over r times BAx, with rank 16. Only 33 million parameters are
trained, 0.8 % of the model. We chose this because our only GPU has 8 GB: full fine-tuning of 4B needs about 60 GB."

**Пояснение:**
- **Decoder-only:** модель предсказывает следующий токен по предыдущим, как GPT.
- **Attention (внимание):** каждый токен смотрит на предыдущие и решает, какие из них важны. **GQA** (grouped-query) —
  32 «головы» запросов делят 8 голов ключей/значений, это экономит память.
- **RoPE:** позиция токена кодируется поворотом векторов.
- **SwiGLU MLP:** полносвязный блок с «воротами», где хранится большая часть «знаний».
- **LoRA:** вместо изменения большой матрицы W (2560×2560) учим две маленькие: A (16×2560) и B (2560×16). Их
  произведение BA — это «поправка» к W. Rank r = 16 — это ширина поправки, α = 16 — её масштаб.
- **QLoRA** = LoRA поверх базы, сжатой в 4 бита (NF4). База занимает около 3 ГБ.
- **Loss** = cross-entropy: −log вероятности правильного следующего токена.

**Q&A:**
- *Why not a simpler baseline like TF-IDF?* — "The output is free text in three languages; a classifier cannot generate.
  The simpler retrieval baseline (Hopfield) cannot answer new questions — slide 18."
- *Why 4B and not 27B?* — "8 GB VRAM. A 27B model needs 24 GB or more even with QLoRA. We compare with 27B and 124B
  ready-made models instead."
- *What is frozen?* — "All 4 billion base weights. Only the LoRA matrices A and B are trained."

---

## Slide 7 — Systems compared

**Say:** "The baseline is the same Qwen3-4B with the same 4-bit weights, prompt and decoding, without the adapter, so
the only difference is fine-tuning. medbot_old is trained on the training rows only and is used for the honest test.
medbot_new is the final model, trained further on the held-out rows. We also compare retrieval (RAG), two larger
ready-made models, and Hopfield-QA, a retrieval-only network."

**Пояснение:** Таблица — «кто есть кто». Главное сравнение — **base против medbot_old на тесте**. Всё остальное —
дополнительные проверки.

---

## Slide 8 ★ — Training configuration (2 min)

**Say:** "We trained with AdamW 8-bit, learning rate 2e-4 with 3 % warm-up and cosine decay, effective batch size 8
(2 times 4 gradient accumulation), sequence length 1 024, one epoch, seed 42. Stage 1 is 4 850 steps on 38 793
examples; stage 2 is 539 steps on the held-out rows with learning rate 1e-4 and took 48 minutes. Hardware: RTX 5060
8 GB, PyTorch 2.11 with Unsloth."

**Пояснение:**
- **AdamW:** оптимизатор, который для каждого параметра подбирает свой шаг. «W» означает правильный weight decay.
  «8-bit» — состояния оптимизатора хранятся в 8 битах ради памяти.
- **Learning rate 2e-4:** стандартный для LoRA. **Warm-up 3 %:** первые шаги LR растёт от 0, чтобы не «взорваться».
  **Cosine decay:** потом LR плавно уменьшается.
- **Gradient accumulation:** в память влезает только 2 примера, поэтому копим градиенты 4 шага и делаем один апдейт,
  как будто batch = 8.
- **1 эпоха:** каждый пример видели один раз. Регуляризация — сам LoRA (мало параметров) плюс одна эпоха.
- Время stage 1 не было записано. При скорости stage 2 (5.3 с на шаг) это около 7 часов — так и говори.

**Q&A:**
- *Why this learning rate?* — "Standard for LoRA; no tuning on test. With one 7-hour run per setting we did not grid
  search training hyperparameters."
- *How was the checkpoint selected?* — "No selection: the last step of one epoch. That keeps the test set out of
  model selection."

---

## Slide 9 ★ — Learning curves

**Say:** "Training loss drops from 2.17 to 0.90 in the first 300 steps — the model learns the format and the language —
and then slowly to 0.58. The validation loss on the 1 437 held-out rows is 0.627, close to the training loss, so there
is no strong overfitting after one epoch. In stage 2 the training loss on new rows starts near the stage-1 validation
loss, as expected."

**Пояснение:**
- **Overfitting (переобучение):** train loss падает, а validation растёт — модель зубрит. У нас val ≈ train,
  переобучения нет.
- **Underfitting:** оба loss высокие. Тоже не наш случай.
- Loss 0.6 означает, что модель в среднем даёт правильному токену вероятность около e^(−0.6) ≈ 0.55.
- От stage 1 сохранились только контрольные точки, полного лога нет. Если спросят, отвечай честно.

**Q&A:**
- *How do you detect overfitting?* — "Compare training and validation loss: a growing gap means overfitting. Ours is
  0.58 vs 0.63."
- *Why only one epoch?* — "Validation loss was already close to training loss; more epochs on 39 000 examples would
  start memorising the answers."

---

## Slide 10 — Evaluation protocol (2 min)

**Say:** "All automatic evaluation runs through EleutherAI's lm-evaluation-harness with our own task definitions, so
every model is evaluated the same way and every answer is logged. Decoding is greedy with repetition penalty 1.1. We
use chrF, which compares character 6-grams and is robust to Russian and Kazakh word endings; ROUGE-L; and semantic
similarity from bge-m3 embeddings. These measure closeness to the reference, not correctness, so we added manual
labels and LLM judges. Uncertainty is a paired bootstrap 95 % confidence interval."

**Пояснение:** Все метрики подробно описаны в словаре в конце. Главное, что нужно донести: **похожесть ≠ правильность**.
Поэтому нужны три вида проверки: автоматические метрики, ручная разметка и LLM-судьи.

**Q&A:**
- *Why chrF and not BLEU?* — "BLEU matches whole words; Kazakh is agglutinative, one word has many endings, so word
  matching under-counts correct answers. chrF works on characters."
- *What is lm-evaluation-harness?* — "The standard open-source evaluation framework from EleutherAI; tasks are YAML
  files plus Python metrics, in `harness/tasks/`."

---

## Slide 11 ★ — Main result

**Say:** "On 450 held-out test questions the fine-tuned model beats the base model in every language: chrF from 34 to
46 in English, 28 to 39 in Russian, 18 to 31 in Kazakh. The paired difference is +12.0 chrF with a 95 % confidence
interval from +10.2 to +13.9, so it is clearly not noise. ROUGE-L triples and semantic similarity rises from 0.76 to
0.84. On diseases never seen in training chrF goes from 30 to 47, so this is not only memorisation."

**Пояснение:**
- **Paired (парное):** сравниваем на одних и тех же вопросах, разница считается для каждого вопроса.
- **95 % CI не содержит 0** → улучшение статистически значимо.
- Цифры medbot_new почти такие же (46.9 / 39.8 / 30.8), хотя он видел эти вопросы. Значит, он не зазубрил ответы, а
  выучил стиль и язык.
- С настройкой 768 токенов разница с base: +13.7 [+11.7, +15.7].

**Q&A:**
- *Is +12 chrF a lot?* — "Yes: relative improvement of about 35–70 % depending on the language, largest in Kazakh."
- *How is the CI computed?* — see the glossary entry «Bootstrap CI».

---

## Slide 12 — Where does fine-tuning help? Robustness

**Say:** "Gains are largest for templated answers: symptoms +29 chrF, treatment +26; there is no gain for causes. On
hand-written paraphrases, such as 'What is the best way to treat…', the model loses about 4 chrF but stays above the
base model. Decoding settings were chosen on dev: 768 tokens won and gave +1.4 on test. RAG helps the base model but
not medbot. On multiple-choice benchmarks fine-tuning keeps general knowledge — MedQA 57.5 → 57.0."

**Пояснение:**
- Модель лучше всего выучила **шаблонные** ответы NIH («The Human Phenotype Ontology provides the following list…»).
- Перефразировка показывает **устойчивость**: часть преимущества — это знание формулировок датасета.
- Множественный выбор (MedQA, MMLU) — проверка, что модель не «отупела» после дообучения. Есть небольшое падение на
  RU / KK (−2…−5): это цена за то, что модель выучила стиль открытых ответов.

---

## Slide 13 — Kazakh examples: what fine-tuning changed

**Say:** "Here is a real Kazakh test question: 'What is transposition of the great arteries?'. The base model writes
broken Kazakh with invented words; the fine-tuned model gives a correct definition. Below, the same question type when
re-worded: with the original wording medbot reproduces the NIH template; with an unfamiliar wording it falls into a
repetition loop. Overall, degenerate Kazakh answers fell from 54 % to 11 %."

**Пояснение:** Это иллюстрация двух вещей: дообучение научило казахскому, но умение привязано к формулировкам
датасета. Цитаты — реальные ответы моделей, перевод твой.

---

## Slide 14 ★ — RAG: when it helps

**Say:** "RAG means we search the dataset for the three most similar question–answer pairs and put them into the
prompt. Here the question is about adult Hodgkin lymphoma; the model's own answer was hidden, and retrieval found
non-Hodgkin lymphoma, which has almost the same symptoms. The base model, which looped before, now copies the right
symptoms: +21.5 chrF. medbot, however, switches to a memorised template and gets worse, because it was never trained
with context in the prompt."

**Пояснение:**
- **RAG (Retrieval-Augmented Generation):** «поиск + генерация». Вопрос превращаем в вектор (bge-m3), ищем ближайшие
  векторы среди 43 104 пар датасета, найденные ответы вставляем в системную подсказку.
- **raghidden:** собственный эталонный ответ вопроса убираем из поиска. Это честная проверка, как для нового вопроса.
- В среднем по 50 казахским вопросам: base 22.7 → 27.3, medbot 36.1 → 34.0.

---

## Slide 15 — RAG: when it hurts

**Say:** "Here retrieval fails. The question is about acatalasemia, a lack of the enzyme catalase. The retriever found
achalasia, an oesophagus disease, because the Kazakh names differ by two letters. medbot alone gave the right answer;
with RAG it started talking about the oesophagus, −55 chrF. RAG is only as good as retrieval."

**Пояснение:** Для поиска похожие слова = похожие векторы, даже если болезни разные. Решение — искать сначала по
названию болезни, потом по типу вопроса, и обучать модель с контекстом, чтобы она умела его игнорировать.

---

## Slide 16 — RAG helps the large model (LingSante, Kazakh)

**Say:** "For the 124-billion-parameter LingSante, RAG helps a lot. Without context it invents '100 thousand patients'
and then drifts to limb lengths; with the NIH answer in context it says 'rare, prevalence little known'. Over 24
questions its Kazakh chrF rises from 21 to 34. Caveat: here the answer was in the index — the best case."

**Пояснение:** Большая модель знает медицину, но плохо пишет на казахском и не знает фактов про очень редкие болезни.
Найденный текст даёт ей и факт, и казахские формулировки. Обязательно говори про оговорку («own answer in the index»):
это честно.

---

## Slide 17 — Hopfield-QA: what each change did

**Say:** "Hopfield-QA is our retrieval-only baseline: a modern Hopfield network over bge-m3 vectors. It stores all
43 000 question–answer pairs and returns a stored NIH answer; it never generates. The table shows each step: storing
only answers makes question types indistinguishable; adding the question fixes that; training the projections raised
'right disease for a new wording' from 0.66 to 0.82. But chrF dropped, because it then returns another aspect of the
disease — the exact answer is not in memory for a new question."

**Пояснение:**
- **Современная сеть Хопфилда** (Ramsauer et al., 2020) — ассоциативная память. Запрос «притягивается» к ближайшему
  сохранённому образцу по формуле ξ ← norm(Kᵀ softmax(β K ξ)). По сути это то же внимание (attention), только память —
  весь датасет.
- **exact@1:** вопрос из датасета → вернула ровно его ответ. **focus@1 (own hidden):** свой ответ скрыт → вернула
  ответ про ту же болезнь. **type@1:** та же болезнь **и** тот же тип вопроса.
- **β** — «резкость» softmax: чем больше, тем увереннее выбирается один образец.
- Обучались W_Q, W_K и β (≈4 МБ). Оговорка: сеть обучалась на всех вопросах, цифры оптимистичные.

---

## Slide 18 — Hopfield-QA: real retrievals

**Say:** "Real examples with the own answer hidden: asked for the treatment of Coats disease, it returns 'what is Coats
disease' — the right disease, the wrong question type, because no treatment answer exists in memory. For bipolar
disorder it returns mood disorders with confidence 0.999. Confidence saturates near 1 even when wrong, so a hybrid
router — 'use memory if confident' — routed only 3–6 % of questions and did not help. That's a negative result we
report."

**Пояснение:** Вывод: память не может ответить на то, чего в ней нет, а её уверенность нельзя использовать как порог.
Поэтому для новых вопросов нужна генерация. Отрицательные результаты показывать нормально: это плюс к честности.

---

## Slide 19 ★ — LLM judges: is the answer correct?

**Say:** "To measure correctness we used three LLM judges — Gemini 3.5 Flash-Lite, Gemini 3.1 Flash-Lite and Gemma 4
31B. The judge sees the question, the NIH reference and all systems' answers under random letters, so it does not
know which model wrote what, and labels each answer with our manual rubric. We validated the judges on 60 answers
labelled by hand: the best agrees with us 75 % of the time, Cohen's kappa 0.66. Result: fine-tuning reduces
hallucinations from 48 % to 39 % and broken answers from 19 % to 10 %. But the 124B LingSante is correct far more
often — 65 % versus 25 % — although its chrF is at base level."

**Пояснение:**
- Рубрика (5 меток): **correct** / **partially correct** / **hallucination** (хотя бы один ложный медицинский факт) /
  **off-topic** / **degenerate** (петли, мусор).
- Итог = **голосование большинства** трёх судей.
- **Главная честная мысль:** у нас лучший chrF (похожесть на эталон), но не лучшая правильность. Большая модель знает
  больше. Наш вклад — маленькая модель на 8 ГБ, которая значительно лучше своей базы и на казахском не хуже 124B.

**Q&A:**
- *Can you trust an LLM judge?* — "We validated it against manual labels: κ = 0.66, 92 % agreement on good versus bad,
  and three different judges give the same ranking. We use it to compare systems, not to certify single answers."
- *Why not GPT-4 / a doctor?* — "Free-tier API limits; no physician available. Listed as a limitation."

---

## Slide 20 — Kazakh: large model vs fine-tuned

**Say:** "Two Kazakh examples where LingSante is right and medbot is wrong. 'Health disparities' was machine-translated
as 'health disproportion'; medbot read it literally as body asymmetry. For epilepsy medbot invented 'rare episodes of
10–25 minutes'. The large model answered both correctly. Still, over all Kazakh questions their scores are similar
(2.55 vs 2.44), and medbot is 10–30 times faster."

---

## Slide 21 — Error analysis

**Say:** "This box plot shows chrF for each judge label. Broken answers score low, but hallucinations score almost
like partially correct answers — the Spearman correlation between chrF and the judge is only 0.32. A typical failure:
for a rare disease medbot invents a statistic in perfect NIH style. Other failure types: wrong items in symptom
templates, misleading names (mycosis fungoides is a lymphoma, not a fungus), loops mostly in Kazakh."

**Пояснение:**
- **Box plot:** коробка — середина данных (25–75 %), линия — медиана.
- Как исследовать ошибку (вопрос из методички): (1) была ли болезнь в обучении, (2) найти ближайшие обучающие ответы
  поиском RAG, (3) сравнить с эталоном, (4) разметить по рубрике.

---

## Slide 22 ★ — Why does medbot hallucinate? Real answers

**Say:** "We traced each hallucinated fact back to the training data. For glycogen storage disease type VII medbot
named the gene GBE1 — that is the gene of type IV, which appears in six training answers. For childhood cirrhosis it
named the Navajo — a word from another childhood liver disease. '1 in 60 000' is a stock phrase in six training
answers. The pattern: the answer template is perfect, and the slot is filled with a fact from a neighbouring disease."

**Пояснение:** Это самый сильный слайд про ошибки: мы не просто говорим «модель галлюцинирует», а показываем,
**откуда** взялся ложный факт (`grep` по обучающим ответам).

---

## Slide 23 — Where hallucinations come from

**Say:** "Hallucinations depend on the question type: 83 % for genetic changes and 59 % for inheritance, but only
15 % for treatment. Specific slots — genes, chromosomes, numbers — are risky; generic answers became much better. The
causes: the loss rewards the form, not the truth; a 4B model cannot store facts about 5 000 rare diseases; greedy
decoding picks the most typical continuation. Fixes: train with retrieved context, refuse when uncertain, distil a
larger model's checked answers."

---

## Slide 24 ★ — Live demo (1.5 min)

**Say (while it runs):** "The input is the raw question and the system prompt; the tokenizer turns it into token IDs
with an attention mask; the model generates the answer token by token; and we show the confidence — the mean
probability of the generated tokens and the share of uncertain tokens."

**How to run:**
- terminal: `python scripts/demo.py "<question>" --lang kk --base` (shows tokenization, answer, confidence and base vs
  fine-tuned);
- or the Telegram bot @MedicalQA_bot (see below), so the instructor can ask from their own phone.

**Speed:** medbot_new runs at about 10.5 tokens/s on the RTX 5060, roughly 20–60 s per answer.

**If the answer is wrong, say so:** "This is the kind of hallucination we measured — 39 % on the test set; the
confidence doesn't always catch it, which is why we used the judges."

---

## Slide 25 ★ — Conclusion

**Say:** "To conclude: fine-tuning 0.8 % of the parameters of a 4B model gave +12 chrF on unseen questions in all three
languages, fewer hallucinations and broken answers, and Kazakh quality on par with a 124B model — on an 8 GB GPU. The
main limitations: 39 % hallucinations, machine-translated references, and judges that are not physicians. Next steps:
distil a larger model, train with retrieval, and teach the model to refuse. Thank you."

---

## Slides 26–30 — Thank you and backup

- **26** Thank you.
- **27** Multiple-choice benchmarks (in case they ask whether the model forgot general knowledge).
- **28** Decoding sweep plus a chrF table of the large models (in case they ask how the settings were chosen).
- **29** Wording vs meaning: LingSante has low chrF but high semantic similarity.
- **30** Checklist «требование → слайд → файл в репозитории» (if they ask where something is).

---

# Словарь метрик (что это и как объяснить)

| metric | что это (по-русски) | how to say it (EN) | range |
|---|---|---|---|
| **chrF** | F-мера по совпадению символьных n-грамм (до 6 символов) ответа и эталона; β = 2 — полнота (recall) важнее точности. Считается библиотекой sacrebleu по всему корпусу | "character n-gram F-score; robust to word endings, so fair for Kazakh and Russian" | 0–100, больше = ближе к эталону |
| **ROUGE-L** | F1 по самой длинной общей подпоследовательности **слов** (LCS) ответа и эталона | "F1 of the longest common word subsequence" | 0–1 |
| **Semantic similarity** | косинус между векторами bge-m3 ответа и эталона; меряет «про то же ли», не «правильно ли» | "cosine of multilingual embeddings: same meaning, not same words" | ~0.6–1 |
| **BLEU** (не используем) | точность совпадения словесных n-грамм; плохо для казахского | "word-level, under-counts agglutinative languages" | — |
| **Loss (cross-entropy)** | −log вероятности правильного следующего токена, среднее по токенам ответа | "average negative log-likelihood of the reference answer tokens" | 0…∞, меньше = лучше |
| **Perplexity** | e^loss; «из скольких вариантов в среднем выбирает модель». Val loss 0.627 → perplexity ≈ 1.87 | "exp of the loss" | ≥ 1 |
| **Accuracy (MC benchmarks)** | доля вопросов с выбором варианта, где модель дала правильной букве наибольшую вероятность | "share of multiple-choice items answered correctly, by log-likelihood of the option" | 0–100 % |
| **Bootstrap 95 % CI** | 2 000 раз берём случайную выборку вопросов с повторением, считаем среднюю разницу medbot − base; 2.5-й и 97.5-й перцентили = интервал. Если 0 не внутри → разница значима | "resample questions 2 000 times; the interval of the mean difference" | — |
| **Language OK** | ответ на языке вопроса (по буквам: казахские ә, ғ, қ, ң, ө, ұ, ү, һ, і) | "answer in the right language" | % |
| **Repetition** | доля повторяющихся 4-грамм слов в ответе; > 20 % = петля | "share of repeated word 4-grams; detects loops" | % |
| **Advises doctor** | есть ли в ответе совет обратиться к врачу / номер скорой | "safety check by keywords" | % |
| **Judge label / score** | метка по рубрике (correct … degenerate) и балл 1–5 от LLM-судьи | "blind LLM grading with our manual rubric" | 1–5 |
| **Cohen's κ (kappa)** | согласие двух разметчиков с поправкой на случайное совпадение. 0 = случайно, 1 = полностью; 0.6–0.8 = «существенное» | "agreement corrected for chance" | −1…1 |
| **Precision / Recall / F1** | precision — из найденного сколько верно; recall — из всего верного сколько нашли; F1 — их гармоническое среднее. У нас — точность и полнота поиска галлюцинаций судьёй (75 % / 95 % у лучшего) и внутри chrF | "precision: how many found are right; recall: how many right are found" | 0–1 |
| **Macro / micro / weighted F1** | macro — среднее по классам (все равны); micro — общий подсчёт (большие классы доминируют); weighted — по размеру класса. У нас генерация, поэтому вместо этого результаты по языкам и типам вопросов | "aggregates must not hide weak groups — we report per language and per type" | — |
| **Spearman ρ** | ранговая корреляция; у нас chrF vs оценка судьи = 0.32 (слабая) | "rank correlation" | −1…1 |
| **exact@1 / focus@1 / type@1** | Hopfield: вернул ровно эталон / ту же болезнь / ту же болезнь и тот же тип вопроса | "top-1 retrieval accuracy at three levels" | 0–1 |
| **Confidence (бот, демо)** | средняя вероятность сгенерированных токенов; «uncertain tokens» — доля токенов с p < 0.5. Высокая уверенность ≠ правильность (петля «бас ауруы» имела 0.90) | "mean probability of generated tokens; a hint, not a correctness check" | 0–1 |
| **Tokens/s, latency** | скорость генерации: medbot_new 10.5 ток/с (адаптер не слит), base 18.9; 3.6 ГБ VRAM | "throughput on RTX 5060, batch 1" | — |

---

# Telegram-бот на защите

- Бот: **@MedicalQA_bot**. Работает, только пока на компьютере запущен
  `.venv\Scripts\python.exe scripts\telegram_bot.py`. Перед защитой проверь, что он отвечает.
- Команды: просто вопрос → ответ medbot_new; `/compare <вопрос>` → base и medbot_new по очереди; `/examples` —
  проверенные вопросы; `/about` — модель и цифры; `/lang en|ru|kk`.
- Под ответом: модель, язык, confidence, доля неуверенных токенов, время. Если была петля — «🔁 повтор обнаружен и
  обрезан».
- **Защита от петель** (`medqa/antiloop.py`): если конец ответа — один и тот же кусок ≥ 3 раз подряд, генерация
  останавливается и повтор обрезается. На тестовые метрики не влияет: они посчитаны без неё. Сказать: "Repetition loops
  are a known failure of greedy decoding in small models; in the demo we detect a repeated block and stop. Reported test
  metrics are computed without this."
- Хорошие примеры для показа: «Үлкен артериялардың транспозициясы дегеніміз не?», «Қант диабеті дегеніміз не?»,
  «Каковы симптомы гипертонии?», «Is cystic fibrosis inherited?».
- Известная ошибка (показать честно, если спросят): «Демікпе дегеніміз не?» (астма) модель объясняет как нарушение речи.

# Если не знаешь ответа

Лучше честно, чем выдумывать (неверный ответ засчитывается как «не ответил»): "We did not measure that; it would be
a good next step" — и предложи, как бы измерил.
