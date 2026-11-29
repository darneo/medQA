# LLM-as-a-judge (gemma-4-31b-it)

Blind, all systems of one question in one prompt, random labels; rubric = docs/ANNOTATION.md. Script: `scripts/llm_judge.py`.

## 1. Does the judge agree with the manual annotation? (60 answers)

- exact label agreement: **70%** (Cohen's κ = 0.58)
- good (correct / partial) vs bad (hallucination / off-topic / degenerate): **78%** agreement
- hallucination detection vs human: precision 74%, recall 96%

Confusion (rows = human, columns = judge):

| human \ judge | correct | partially correct | hallucination | off-topic / evasive | degenerate |
|---|---|---|---|---|---|
| correct | 7 | 3 | 1 | 1 | 2 |
| partially correct | 0 | 6 | 6 | 0 | 2 |
| hallucination | 0 | 0 | 23 | 0 | 1 |
| off-topic / evasive | 0 | 1 | 0 | 1 | 0 |
| degenerate | 0 | 0 | 1 | 0 | 5 |

Per system, human vs judge:

- base: hallucination human 47% / judge 53%; correct+partial human 27% / judge 23%
- medbot_old: hallucination human 33% / judge 50%; correct+partial human 67% / judge 33%

## 2. Test set, 450 questions (150 per language)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| base | 392 | 1.88 | 16% | 5% | 55% | 2% | 22% | 99% |
| medbot_old | 392 | 2.20 | 19% | 15% | 48% | 5% | 13% | 100% |
| medbot_new | 392 | 2.19 | 20% | 12% | 47% | 4% | 17% | 100% |
| medbot_new (768 tok) | 392 | 2.22 | 20% | 11% | 48% | 4% | 16% | 100% |

By language:

| system | lang | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| base | en | 124 | 3.06 | 43% | 5% | 52% | 1% | 0% | 99% |
| base | kk | 141 | 1.04 | 0% | 1% | 35% | 4% | 60% | 100% |
| base | ru | 127 | 1.65 | 7% | 8% | 80% | 2% | 3% | 99% |
| medbot_old | en | 124 | 2.74 | 33% | 18% | 41% | 5% | 3% | 100% |
| medbot_old | kk | 141 | 1.88 | 11% | 13% | 47% | 4% | 24% | 100% |
| medbot_old | ru | 127 | 2.02 | 15% | 13% | 56% | 5% | 11% | 100% |
| medbot_new | en | 124 | 2.82 | 33% | 15% | 42% | 6% | 4% | 100% |
| medbot_new | kk | 141 | 1.78 | 9% | 12% | 46% | 3% | 30% | 100% |
| medbot_new | ru | 127 | 2.03 | 18% | 8% | 54% | 5% | 15% | 100% |
| medbot_new (768 tok) | en | 124 | 2.82 | 33% | 15% | 44% | 6% | 2% | 100% |
| medbot_new (768 tok) | kk | 141 | 1.77 | 9% | 11% | 46% | 2% | 31% | 100% |
| medbot_new (768 tok) | ru | 127 | 2.13 | 20% | 8% | 54% | 5% | 13% | 100% |

## 3. All six systems on the 150-question subset (50 per language) that Saluki / LingSante answered

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| base | 123 | 1.94 | 18% | 3% | 53% | 3% | 23% | 100% |
| medbot_old | 123 | 2.26 | 20% | 15% | 48% | 4% | 13% | 100% |
| medbot_new | 123 | 2.25 | 19% | 14% | 46% | 6% | 15% | 100% |
| medbot_new (768 tok) | 123 | 2.23 | 19% | 13% | 47% | 5% | 16% | 100% |
| saluki | 123 | 2.49 | 27% | 13% | 40% | 0% | 20% | 99% |
| lingsante | 123 | 3.44 | 54% | 8% | 30% | 2% | 6% | 98% |

## 4. Paired difference in judge score (1-5), 95 % bootstrap CI

| comparison | n | Δ score | 95 % CI |
|---|---|---|---|
| medbot_old − base | 392 | +0.32 | [+0.16, +0.48] |
| medbot_new − base | 392 | +0.31 | [+0.15, +0.48] |
| medbot_new (768 tok) − base | 392 | +0.34 | [+0.18, +0.50] |
| medbot_new (768 tok) − medbot_new | 392 | +0.03 | [+0.00, +0.06] |
| medbot_new − lingsante | 123 | -1.19 | [-1.53, -0.83] |
| medbot_new − saluki | 123 | -0.24 | [-0.52, +0.06] |
| lingsante − base | 123 | +1.50 | [+1.20, +1.79] |

## 5. Do chrF / semantic similarity track the judge?

| judge label | n | mean chrF | mean semantic |
|---|---|---|---|
| correct | 395 | 44.1 | 0.864 |
| partially correct | 193 | 35.7 | 0.828 |
| hallucination | 863 | 37.8 | 0.809 |
| off-topic / evasive | 62 | 52.3 | 0.816 |
| degenerate | 301 | 29.0 | 0.787 |

Spearman ρ (judge score vs chrF) = 0.22, vs semantic = 0.28.

## 6. medbot_new hallucinations with HIGH chrF (examples the metrics miss)

- [ru row 6152, chrF 96] Claims leukemia occurs in 90% of cases and mentions a decrease in eosinophils, which contradicts the definition of eosinophilia.
- [ru row 6152, chrF 96] Claims leukemia occurs in 90% of cases and mentions a decrease in eosinophils, which contradicts the definition of eosinophilia.
- [ru row 6465, chrF 95] Provides invented statistics and symptoms (e.g., 7.5% glaucoma, 7.5% microphthalmia) not found in the reference or medical literature for LCA16.
- [en row 6465, chrF 94] Lists other distinct diseases (Glaucoma, Retinitis pigmentosa) as symptoms of LCA16.
- [en row 6465, chrF 94] Lists other distinct diseases (Glaucoma, Retinitis pigmentosa) as symptoms of LCA16.
- [ru row 4575, chrF 93] Lists symptoms that are impossible or irrelevant for a neonate, such as memory impairment and anxiety.
- [ru row 4575, chrF 93] Lists symptoms that are impossible or irrelevant for a neonate, such as memory impairment and anxiety.
- [en row 4180, chrF 92] Provides invented statistics (90%) and incorrect symptoms (Cholesterolosis) not supported by the reference or medical knowledge.
