# LLM-as-a-judge (gemini-3.1-flash-lite)

Blind, all systems of one question in one prompt, random labels; rubric = docs/ANNOTATION.md. Script: `scripts/llm_judge.py`.

## 1. Does the judge agree with the manual annotation? (60 answers)

- exact label agreement: **73%** (Cohen's κ = 0.63)
- good (correct / partial) vs bad (hallucination / off-topic / degenerate): **85%** agreement
- hallucination detection vs human: precision 77%, recall 83%

Confusion (rows = human, columns = judge):

| human \ judge | correct | partially correct | hallucination | off-topic / evasive | degenerate |
|---|---|---|---|---|---|
| correct | 8 | 5 | 1 | 0 | 0 |
| partially correct | 1 | 9 | 4 | 0 | 0 |
| hallucination | 0 | 4 | 20 | 0 | 0 |
| off-topic / evasive | 0 | 0 | 0 | 2 | 0 |
| degenerate | 0 | 0 | 1 | 0 | 5 |

Per system, human vs judge:

- base: hallucination human 47% / judge 50%; correct+partial human 27% / judge 27%
- medbot_old: hallucination human 33% / judge 37%; correct+partial human 67% / judge 63%

## 2. Test set, 450 questions (150 per language)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| base | 449 | 2.10 | 17% | 11% | 50% | 4% | 18% | 100% |
| medbot_old | 449 | 2.61 | 19% | 27% | 45% | 4% | 4% | 100% |
| medbot_new | 449 | 2.51 | 17% | 24% | 45% | 3% | 10% | 100% |
| medbot_new (768 tok) | 449 | 2.54 | 19% | 23% | 44% | 4% | 10% | 100% |

By language:

| system | lang | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| base | en | 150 | 3.23 | 44% | 13% | 42% | 1% | 0% | 100% |
| base | kk | 150 | 1.10 | 0% | 1% | 37% | 7% | 55% | 100% |
| base | ru | 149 | 1.97 | 8% | 18% | 71% | 3% | 0% | 100% |
| medbot_old | en | 150 | 3.14 | 33% | 29% | 34% | 3% | 1% | 100% |
| medbot_old | kk | 150 | 2.32 | 12% | 28% | 48% | 5% | 7% | 100% |
| medbot_old | ru | 149 | 2.38 | 13% | 24% | 54% | 5% | 5% | 100% |
| medbot_new | en | 150 | 3.05 | 25% | 35% | 35% | 4% | 1% | 100% |
| medbot_new | kk | 150 | 2.15 | 11% | 20% | 49% | 3% | 17% | 100% |
| medbot_new | ru | 149 | 2.34 | 15% | 19% | 52% | 3% | 11% | 100% |
| medbot_new (768 tok) | en | 150 | 3.06 | 26% | 34% | 35% | 4% | 1% | 100% |
| medbot_new (768 tok) | kk | 150 | 2.14 | 13% | 17% | 45% | 3% | 23% | 100% |
| medbot_new (768 tok) | ru | 149 | 2.43 | 17% | 18% | 53% | 4% | 7% | 100% |

## 3. All six systems on the 150-question subset (50 per language) that Saluki / LingSante answered

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| base | 149 | 2.10 | 16% | 12% | 49% | 3% | 20% | 100% |
| medbot_old | 149 | 2.66 | 21% | 27% | 41% | 7% | 5% | 100% |
| medbot_new | 149 | 2.45 | 17% | 21% | 45% | 5% | 11% | 100% |
| medbot_new (768 tok) | 149 | 2.48 | 20% | 18% | 43% | 5% | 13% | 100% |
| saluki | 149 | 2.93 | 33% | 18% | 38% | 1% | 11% | 100% |
| lingsante | 149 | 3.80 | 58% | 17% | 19% | 1% | 3% | 100% |

## 4. Paired difference in judge score (1-5), 95 % bootstrap CI

| comparison | n | Δ score | 95 % CI |
|---|---|---|---|
| medbot_old − base | 449 | +0.51 | [+0.36, +0.66] |
| medbot_new − base | 449 | +0.41 | [+0.26, +0.56] |
| medbot_new (768 tok) − base | 449 | +0.44 | [+0.29, +0.59] |
| medbot_new (768 tok) − medbot_new | 449 | +0.03 | [-0.00, +0.06] |
| medbot_new − lingsante | 149 | -1.35 | [-1.66, -1.02] |
| medbot_new − saluki | 149 | -0.48 | [-0.76, -0.20] |
| lingsante − base | 149 | +1.70 | [+1.47, +1.93] |

## 5. Do chrF / semantic similarity track the judge?

| judge label | n | mean chrF | mean semantic |
|---|---|---|---|
| correct | 461 | 44.7 | 0.866 |
| partially correct | 437 | 38.1 | 0.838 |
| hallucination | 914 | 36.6 | 0.805 |
| off-topic / evasive | 69 | 46.4 | 0.791 |
| degenerate | 213 | 25.3 | 0.760 |

Spearman ρ (judge score vs chrF) = 0.31, vs semantic = 0.38.

## 6. medbot_new hallucinations with HIGH chrF (examples the metrics miss)

- [ru row 6152, chrF 96] The answer invents specific, high-percentage clinical statistics (e.g., 90% leukemia) that are not supported by medical literature for familial eosinophilia.
- [ru row 6152, chrF 96] The answer invents specific, high-percentage clinical statistics (e.g., 90% leukemia) that are not supported by medical literature for familial eosinophilia.
- [ru row 5547, chrF 94] Includes highly questionable statistics (90% for ureteral anomaly/cystic hygroma) not supported by standard clinical data for DICER1 syndrome.
- [ru row 4575, chrF 93] Lists unrelated symptoms like anxiety, memory impairment, and migraine as features of a neonatal condition.
- [ru row 4575, chrF 93] Lists unrelated symptoms like anxiety, memory impairment, and migraine as features of a neonatal condition.
- [en row 3855, chrF 92] The answer lists symptoms and inheritance patterns that do not match the established clinical profile for SPG39.
- [en row 3855, chrF 92] The answer lists symptoms and inheritance patterns that do not match the established clinical profile for SPG39.
- [ru row 5547, chrF 92] Includes highly questionable statistics (90% for ureteral anomaly/cystic hygroma) not supported by standard clinical data for DICER1 syndrome.
