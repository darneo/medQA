# LLM-as-a-judge (gemini-3.5-flash-lite)

Blind, all systems of one question in one prompt, random labels; rubric = docs/ANNOTATION.md. Script: `scripts/llm_judge.py`.

## 1. Does the judge agree with the manual annotation? (60 answers)

- exact label agreement: **75%** (Cohen's κ = 0.66)
- good (correct / partial) vs bad (hallucination / off-topic / degenerate): **92%** agreement
- hallucination detection vs human: precision 95%, recall 75%

Confusion (rows = human, columns = judge):

| human \ judge | correct | partially correct | hallucination | off-topic / evasive | degenerate |
|---|---|---|---|---|---|
| correct | 10 | 4 | 0 | 0 | 0 |
| partially correct | 4 | 10 | 0 | 0 | 0 |
| hallucination | 1 | 4 | 18 | 1 | 0 |
| off-topic / evasive | 0 | 0 | 0 | 2 | 0 |
| degenerate | 0 | 0 | 1 | 0 | 5 |

Per system, human vs judge:

- base: hallucination human 47% / judge 40%; correct+partial human 27% / judge 33%
- medbot_old: hallucination human 33% / judge 23%; correct+partial human 67% / judge 77%

## 2. Test set, 450 questions (150 per language)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| base | 450 | 2.34 | 24% | 12% | 42% | 4% | 18% | 99% |
| medbot_old | 450 | 2.95 | 32% | 25% | 32% | 6% | 5% | 100% |
| medbot_new | 450 | 2.96 | 32% | 27% | 30% | 5% | 6% | 100% |
| medbot_new (768 tok) | 450 | 2.96 | 35% | 23% | 30% | 5% | 8% | 100% |

By language:

| system | lang | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| base | en | 150 | 3.46 | 53% | 10% | 36% | 1% | 0% | 99% |
| base | kk | 150 | 1.26 | 0% | 11% | 25% | 9% | 54% | 97% |
| base | ru | 150 | 2.30 | 19% | 15% | 63% | 3% | 1% | 100% |
| medbot_old | en | 150 | 3.60 | 55% | 19% | 21% | 4% | 1% | 100% |
| medbot_old | kk | 150 | 2.59 | 19% | 32% | 34% | 7% | 9% | 100% |
| medbot_old | ru | 150 | 2.65 | 23% | 25% | 42% | 6% | 5% | 100% |
| medbot_new | en | 150 | 3.55 | 51% | 21% | 21% | 5% | 1% | 100% |
| medbot_new | kk | 150 | 2.57 | 18% | 35% | 31% | 5% | 11% | 100% |
| medbot_new | ru | 150 | 2.75 | 27% | 25% | 36% | 5% | 7% | 100% |
| medbot_new (768 tok) | en | 150 | 3.58 | 53% | 19% | 21% | 5% | 1% | 100% |
| medbot_new (768 tok) | kk | 150 | 2.55 | 23% | 25% | 31% | 4% | 17% | 100% |
| medbot_new (768 tok) | ru | 150 | 2.77 | 28% | 24% | 37% | 5% | 5% | 100% |

## 3. All six systems on the 150-question subset (50 per language) that Saluki / LingSante answered

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| base | 150 | 2.35 | 23% | 14% | 40% | 6% | 17% | 99% |
| medbot_old | 150 | 2.97 | 36% | 22% | 33% | 4% | 5% | 100% |
| medbot_new | 150 | 2.87 | 32% | 24% | 31% | 5% | 8% | 100% |
| medbot_new (768 tok) | 150 | 2.82 | 33% | 19% | 32% | 5% | 11% | 100% |
| saluki | 150 | 3.27 | 47% | 16% | 29% | 1% | 7% | 100% |
| lingsante | 150 | 3.91 | 65% | 13% | 19% | 0% | 2% | 100% |

## 4. Paired difference in judge score (1-5), 95 % bootstrap CI

| comparison | n | Δ score | 95 % CI |
|---|---|---|---|
| medbot_old − base | 450 | +0.61 | [+0.45, +0.77] |
| medbot_new − base | 450 | +0.62 | [+0.45, +0.79] |
| medbot_new (768 tok) − base | 450 | +0.62 | [+0.46, +0.80] |
| medbot_new (768 tok) − medbot_new | 450 | +0.01 | [-0.02, +0.04] |
| medbot_new − lingsante | 150 | -1.05 | [-1.37, -0.71] |
| medbot_new − saluki | 150 | -0.41 | [-0.69, -0.10] |
| lingsante − base | 150 | +1.56 | [+1.31, +1.82] |

## 5. Do chrF / semantic similarity track the judge?

| judge label | n | mean chrF | mean semantic |
|---|---|---|---|
| correct | 721 | 44.6 | 0.865 |
| partially correct | 435 | 35.2 | 0.819 |
| hallucination | 674 | 35.4 | 0.796 |
| off-topic / evasive | 92 | 41.0 | 0.791 |
| degenerate | 178 | 24.7 | 0.749 |

Spearman ρ (judge score vs chrF) = 0.32, vs semantic = 0.39.

## 6. medbot_new hallucinations with HIGH chrF (examples the metrics miss)

- [ru row 4575, chrF 93] Lists inappropriate adult or older child symptoms like migraine and memory impairment for a neonatal condition.
- [ru row 4575, chrF 93] Includes completely incorrect symptoms for a neonate such as memory impairment, migraine, and anxiety.
- [ru row 3855, chrF 90] Answer is an exact duplicate of Answer A and contains incorrect symptoms for hereditary spastic paraplegia 39.
- [ru row 3855, chrF 90] Answer lists symptoms of a different condition (e.g., autosomal dominant inheritance, parkinsonism) not matching SPG39 reference.
- [ru row 5037, chrF 90] The answer contains completely incorrect HPO database associations.
- [ru row 4655, chrF 89] The answer contains hallucinated statistics and incorrect medical facts not matching the reference.
- [en row 2509, chrF 89] The candidate generates a fabricated HPO list containing many incorrect symptoms.
- [en row 2509, chrF 89] The candidate generates a fabricated HPO list containing many incorrect symptoms.
