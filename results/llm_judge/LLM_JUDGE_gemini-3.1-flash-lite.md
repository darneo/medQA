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
| base | 446 | 2.10 | 17% | 11% | 50% | 4% | 19% | 100% |
| medbot_old | 446 | 2.62 | 19% | 27% | 45% | 4% | 4% | 100% |
| medbot_new | 446 | 2.52 | 17% | 25% | 45% | 3% | 10% | 100% |
| medbot_new (768 tok) | 446 | 2.55 | 19% | 23% | 44% | 4% | 11% | 100% |

By language:

| system | lang | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| base | en | 150 | 3.23 | 44% | 13% | 42% | 1% | 0% | 100% |
| base | kk | 150 | 1.10 | 0% | 1% | 37% | 7% | 55% | 100% |
| base | ru | 146 | 1.97 | 8% | 18% | 71% | 3% | 0% | 100% |
| medbot_old | en | 150 | 3.14 | 33% | 29% | 34% | 3% | 1% | 100% |
| medbot_old | kk | 150 | 2.32 | 12% | 28% | 48% | 5% | 7% | 100% |
| medbot_old | ru | 146 | 2.39 | 13% | 24% | 53% | 5% | 5% | 100% |
| medbot_new | en | 150 | 3.05 | 25% | 35% | 35% | 4% | 1% | 100% |
| medbot_new | kk | 150 | 2.15 | 11% | 20% | 49% | 3% | 17% | 100% |
| medbot_new | ru | 146 | 2.36 | 15% | 19% | 51% | 3% | 11% | 100% |
| medbot_new (768 tok) | en | 150 | 3.06 | 26% | 34% | 35% | 4% | 1% | 100% |
| medbot_new (768 tok) | kk | 150 | 2.14 | 13% | 17% | 45% | 3% | 23% | 100% |
| medbot_new (768 tok) | ru | 146 | 2.45 | 18% | 18% | 52% | 4% | 8% | 100% |

## 3. All six systems on the 150-question subset (50 per language) that Saluki / LingSante answered

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| base | 147 | 2.11 | 16% | 12% | 48% | 3% | 20% | 100% |
| medbot_old | 147 | 2.68 | 21% | 27% | 40% | 7% | 5% | 100% |
| medbot_new | 147 | 2.47 | 18% | 22% | 44% | 5% | 11% | 100% |
| medbot_new (768 tok) | 147 | 2.50 | 20% | 18% | 42% | 5% | 14% | 100% |
| saluki | 147 | 2.94 | 33% | 18% | 37% | 1% | 11% | 100% |
| lingsante | 147 | 3.81 | 59% | 18% | 19% | 1% | 3% | 100% |

## 4. Paired difference in judge score (1-5), 95 % bootstrap CI

| comparison | n | Δ score | 95 % CI |
|---|---|---|---|
| medbot_old − base | 446 | +0.52 | [+0.36, +0.67] |
| medbot_new − base | 446 | +0.42 | [+0.26, +0.58] |
| medbot_new (768 tok) − base | 446 | +0.45 | [+0.29, +0.61] |
| medbot_new (768 tok) − medbot_new | 446 | +0.03 | [-0.00, +0.07] |
| medbot_new − lingsante | 147 | -1.34 | [-1.67, -1.01] |
| medbot_new − saluki | 147 | -0.47 | [-0.76, -0.17] |
| lingsante − base | 147 | +1.70 | [+1.47, +1.96] |

## 5. Do chrF / semantic similarity track the judge?

| judge label | n | mean chrF | mean semantic |
|---|---|---|---|
| correct | 460 | 44.8 | 0.866 |
| partially correct | 434 | 38.2 | 0.839 |
| hallucination | 902 | 36.7 | 0.807 |
| off-topic / evasive | 69 | 46.4 | 0.791 |
| degenerate | 213 | 25.3 | 0.760 |

Spearman ρ (judge score vs chrF) = 0.32, vs semantic = 0.38.

## 6. medbot_new hallucinations with HIGH chrF (examples the metrics miss)

- [ru row 6152, chrF 96] The answer invents specific, high-percentage clinical statistics (e.g., 90% leukemia) that are not supported by medical literature for familial eosinophilia.
- [ru row 6152, chrF 96] The answer invents specific, high-percentage clinical statistics (e.g., 90% leukemia) that are not supported by medical literature for familial eosinophilia.
- [ru row 5547, chrF 94] Includes highly questionable statistics (90% for ureteral anomaly/cystic hygroma) not supported by standard clinical data for DICER1 syndrome.
- [ru row 4575, chrF 93] Lists unrelated symptoms like anxiety, memory impairment, and migraine as features of a neonatal condition.
- [ru row 4575, chrF 93] Lists unrelated symptoms like anxiety, memory impairment, and migraine as features of a neonatal condition.
- [en row 3855, chrF 92] The answer lists symptoms and inheritance patterns that do not match the established clinical profile for SPG39.
- [en row 3855, chrF 92] The answer lists symptoms and inheritance patterns that do not match the established clinical profile for SPG39.
- [ru row 5547, chrF 92] Includes highly questionable statistics (90% for ureteral anomaly/cystic hygroma) not supported by standard clinical data for DICER1 syndrome.
