# LLM-as-a-judge (gemma-4-26b-a4b-it)

Blind, all systems of one question in one prompt, random labels; rubric = docs/ANNOTATION.md. Script: `scripts/llm_judge.py`.

## 1. Does the judge agree with the manual annotation? (60 answers)

- exact label agreement: **75%** (Cohen's κ = 0.66)
- good (correct / partial) vs bad (hallucination / off-topic / degenerate): **88%** agreement
- hallucination detection vs human: precision 86%, recall 90%

Confusion (rows = human, columns = judge):

| human \ judge | correct | partially correct | hallucination | off-topic / evasive | degenerate |
|---|---|---|---|---|---|
| correct | 8 | 3 | 0 | 0 | 1 |
| partially correct | 2 | 5 | 2 | 1 | 1 |
| hallucination | 0 | 1 | 19 | 0 | 1 |
| off-topic / evasive | 0 | 0 | 0 | 2 | 0 |
| degenerate | 0 | 0 | 1 | 0 | 5 |

Per system, human vs judge:

- base: hallucination human 46% / judge 50%; correct+partial human 23% / judge 19%
- medbot_old: hallucination human 35% / judge 35%; correct+partial human 65% / judge 54%

## 2. Test set, 450 questions (150 per language)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| base | 35 | 3.34 | 46% | 11% | 37% | 6% | 0% | 100% |
| medbot_old | 35 | 3.14 | 46% | 9% | 34% | 6% | 6% | 100% |
| medbot_new | 35 | 3.17 | 46% | 11% | 29% | 9% | 6% | 100% |
| medbot_new (768 tok) | 35 | 3.17 | 46% | 11% | 29% | 9% | 6% | 100% |

By language:

| system | lang | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| base | en | 35 | 3.34 | 46% | 11% | 37% | 6% | 0% | 100% |
| medbot_old | en | 35 | 3.14 | 46% | 9% | 34% | 6% | 6% | 100% |
| medbot_new | en | 35 | 3.17 | 46% | 11% | 29% | 9% | 6% | 100% |
| medbot_new (768 tok) | en | 35 | 3.17 | 46% | 11% | 29% | 9% | 6% | 100% |

## 3. All six systems on the 150-question subset (50 per language) that Saluki / LingSante answered

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| base | 8 | 3.62 | 38% | 38% | 25% | 0% | 0% | 100% |
| medbot_old | 8 | 2.62 | 25% | 12% | 38% | 12% | 12% | 100% |
| medbot_new | 8 | 2.62 | 38% | 0% | 25% | 25% | 12% | 100% |
| medbot_new (768 tok) | 8 | 2.62 | 38% | 0% | 25% | 25% | 12% | 100% |
| saluki | 8 | 3.75 | 50% | 25% | 12% | 0% | 12% | 100% |
| lingsante | 8 | 5.00 | 100% | 0% | 0% | 0% | 0% | 100% |

## 4. Paired difference in judge score (1-5), 95 % bootstrap CI

| comparison | n | Δ score | 95 % CI |
|---|---|---|---|
| medbot_old − base | 35 | -0.20 | [-0.83, +0.43] |
| medbot_new − base | 35 | -0.17 | [-0.91, +0.54] |
| medbot_new (768 tok) − base | 35 | -0.17 | [-0.91, +0.54] |
| medbot_new (768 tok) − medbot_new | 35 | +0.00 | [+0.00, +0.00] |
| medbot_new − lingsante | 8 | -2.38 | [-3.50, -1.00] |
| medbot_new − saluki | 8 | -1.12 | [-2.25, -0.38] |
| lingsante − base | 8 | +1.38 | [+0.38, +2.38] |

## 5. Do chrF / semantic similarity track the judge?

| judge label | n | mean chrF | mean semantic |
|---|---|---|---|
| correct | 76 | 41.5 | 0.870 |
| partially correct | 17 | 34.2 | 0.830 |
| hallucination | 46 | 35.2 | 0.784 |
| off-topic / evasive | 10 | 50.7 | 0.856 |
| degenerate | 7 | 40.6 | 0.857 |

Spearman ρ (judge score vs chrF) = 0.09, vs semantic = 0.39.

## 6. medbot_new hallucinations with HIGH chrF (examples the metrics miss)

- [en row 5240, chrF 44] Claims MCTD is inherited in an autosomal dominant manner, which is medically incorrect.
- [en row 5240, chrF 44] Claims MCTD is inherited in an autosomal dominant manner, which is medically incorrect.
- [en row 2107, chrF 43] It incorrectly states the syndrome is caused by a duplication on chromosome 4 instead of chromosome 17.
- [en row 2107, chrF 43] It incorrectly states the syndrome is caused by a duplication on chromosome 4 instead of chromosome 17.
- [en row 9142, chrF 43] The answer incorrectly identifies the MTMR2 gene as the cause of MPAN and incorrectly states that MTMR2 encodes mitofusin 2 (which is encoded by MFN2).
- [en row 9142, chrF 43] The answer incorrectly identifies the MTMR2 gene as the cause of MPAN and incorrectly states that MTMR2 encodes mitofusin 2.
- [en row 8872, chrF 41] Claims the disease is found in Navajo, Apache, and Cherokee populations, which contradicts the specific Ojibway-Cree association.
- [en row 8872, chrF 41] Claims the disease is found in Navajo, Apache, and Cherokee populations, which contradicts the specific Ojibway-Cree association.
