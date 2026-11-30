# LLM-as-a-judge: is the answer medically correct?

chrF, ROUGE-L and embedding similarity measure **closeness to the reference**, not correctness (a hallucination
scores almost like a correct answer, [ANNOTATION.md](ANNOTATION.md)). To grade correctness on the whole test set,
three LLM judges graded every answer. Code: `scripts/llm_judge.py`; raw outputs: `results/llm_judge/`.

## Protocol

- **Judges:** Gemini 3.5 Flash-Lite (primary), Gemini 3.1 Flash-Lite, Gemma 4 31B (Google API, temperature 0).
  Gemini 3.x Flash and Pro were not used: the free tier allows only 20 requests per day for them.
- **Blind and paired:** for each question the judge sees the question, the NIH reference and the answers of **all**
  systems together, under random letters in random order. It does not know which model wrote which answer.
- **Rubric:** the same as the manual annotation: degenerate / off-topic / hallucination / partially correct /
  correct. Each answer also gets a 1–5 score and a language check.
- **Validation:** the judges graded the 60 manually labelled answers first (30 base, 30 medbot_old).
- **Test set:** the 450 held-out test questions (150 per language) for base, medbot_old, medbot_new and
  medbot_new with 768 tokens. Saluki 27B and LingSante 124B answered 150 of them (50 per language), and those are
  compared on that subset. Gemma 4 31B judged 392 of the 450 questions (the API was overloaded).
- **Final label:** majority vote of the three judges (at least 2 of 3; otherwise the primary judge decides). The
  score is the mean of the judges.

## 1. Can the judges be trusted? (agreement with the 60 manual labels)

| judge | exact agreement | Cohen's κ | good vs bad | hallucination recall / precision |
|---|---|---|---|---|
| **Gemini 3.5 Flash-Lite** | 75 % | **0.66** | 92 % | 75 % / 95 % |
| Gemini 3.1 Flash-Lite | 73 % | 0.63 | 85 % | 83 % / 77 % |
| Gemma 4 31B | 70 % | 0.58 | 78 % | 96 % / 74 % |

The judges agree with each other at κ = 0.51–0.64 on the test answers. Most disagreements are between "partially
correct" and "hallucination": the judges are stricter than the human annotator on small factual errors. Agreement is
moderate to substantial, so the judges are good for comparing systems, but not for grading a single answer.

## 2. Test set: 450 held-out questions, majority vote

| system | score 1–5 | correct | partially | hallucination | off-topic | degenerate |
|---|---|---|---|---|---|---|
| base Qwen3-4B | 2.13 | 21 % | 8 % | 48 % | 4 % | 19 % |
| medbot_old | 2.61 | 26 % | 21 % | 41 % | 6 % | 5 % |
| **medbot_new** | 2.57 | 26 % | 22 % | 39 % | 4 % | 10 % |
| medbot_new, 768 tokens | 2.59 | 28 % | 18 % | 39 % | 4 % | 11 % |

Paired difference in judge score (primary judge, 95 % bootstrap CI): **medbot_new − base = +0.62 [+0.45, +0.79]**.
The other judges agree: +0.41 [+0.26, +0.56] and +0.31 [+0.15, +0.48].

Fine-tuning gives more correct or partially correct answers (29 % → 48 %), fewer hallucinations (48 % → 39 %) and
far fewer broken answers (19 % → 10 %). The 768-token setting does not change correctness (+0.01 [−0.02, +0.04]);
it only lengthens answers.

## 3. Larger models: 150-question subset (50 per language)

| system | score 1–5 | correct | partially | hallucination | degenerate | score EN / RU / KK |
|---|---|---|---|---|---|---|
| base Qwen3-4B | 2.15 | 21 % | 9 % | 47 % | 19 % | 3.12 / 2.18 / 1.14 |
| medbot_new | 2.53 | 25 % | 19 % | 39 % | 12 % | 3.07 / 2.27 / 2.25 |
| Saluki 27B | 2.93 | 40 % | 15 % | 33 % | 12 % | 3.59 / 3.29 / 1.92 |
| **LingSante 124B-MoE** | **3.76** | **65 %** | 11 % | **21 %** | 3 % | **4.63 / 4.22** / 2.44 |
| medbot_old | 2.65 | 29 % | 21 % | 39 % | 5 % | 3.18 / 2.21 / **2.55** |

**This is the most important correction to the chrF results.** On chrF, LingSante is at the level of the base model
(33 / 32 / 25 vs medbot 49 / 43 / 36). The judges, however, find it **correct much more often than medbot**: all
three agree, and the gap is significant (medbot_new − LingSante = −1.05 [−1.37, −0.71] with the primary judge).
The answers have about the same median length (109 vs 104 words), so this is not a length bias. LingSante knows more
medicine; it just does not write in the MedQuAD wording.

**In Kazakh, the fine-tuned 4B model is on par with the 124B model** (2.55 / 2.25 vs 2.44) and better than Saluki
27B (1.92). The base 4B model is almost useless in Kazakh (1.14, 54 % degenerate).

## 4. Do the automatic metrics track correctness?

Mean metric per judge label, all judged answers (primary judge):

| judge label | n | chrF | semantic |
|---|---|---|---|
| correct | 721 | 44.6 | 0.865 |
| partially correct | 435 | 35.2 | 0.819 |
| hallucination | 674 | 35.4 | 0.796 |
| degenerate | 178 | 24.7 | 0.749 |

Spearman correlation of the judge score with chrF is 0.32, and with semantic similarity 0.39. The metrics separate
broken answers from real ones, but **cannot tell a hallucination from a partially correct answer**. Some medbot
hallucinations have chrF around 90: the model reproduces a MedQuAD symptom list (an HPO table) almost word for word,
but for the wrong disease.

## Conclusions

1. Fine-tuning makes the 4B model clearly better than its base on correctness too, not only on similarity metrics.
2. **The fine-tuned 4B model is not more correct than a 124B model.** Its advantage is the MedQuAD style, the
   language (especially Kazakh) and its small size: it runs on 8 GB at about 10 tokens/s, while LingSante needs
   RAM offloading and is 10–30× slower.
3. A hallucination rate of 39 % means the model must not be used without a doctor.
4. Next step: distill the knowledge of the large model, i.e. train the 4B model on answers checked by the judge,
   instead of only the MedQuAD references.

**Limitations.** The judges are LLMs, not physicians. They were validated only on base and medbot answers. The Kazakh
references are machine-translated, and some of the judges' Kazakh skill is unknown.
