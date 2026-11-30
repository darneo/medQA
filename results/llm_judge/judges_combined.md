| judge | test answers judged | exact agreement with human (60) | κ | good-vs-bad agreement | hallucination recall / precision |
|---|---|---|---|---|---|
| gemini-3.5-flash-lite | 2100 | 75% | 0.66 | 92% | 75% / 95% |
| gemini-3.1-flash-lite | 2094 | 73% | 0.63 | 85% | 83% / 77% |
| gemma-4-31b-it | 1814 | 70% | 0.58 | 78% | 96% / 74% |

Agreement between judges on the test answers (same answers, Cohen's κ on the 5 labels):

| pair | n | exact | κ |
|---|---|---|---|
| gemini-3.5-flash-lite vs gemini-3.1-flash-lite | 2094 | 72% | 0.62 |
| gemini-3.5-flash-lite vs gemma-4-31b-it | 1814 | 64% | 0.51 |
| gemini-3.1-flash-lite vs gemma-4-31b-it | 1808 | 74% | 0.64 |

## Majority vote of the three judges

All 450 test questions:

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| base | 450 | 2.13 | 21% | 8% | 48% | 4% | 19% | 100% |
| medbot_old | 450 | 2.61 | 26% | 21% | 41% | 6% | 5% | 100% |
| medbot_new | 450 | 2.57 | 26% | 22% | 39% | 4% | 10% | 100% |
| medbot_new (768 tok) | 450 | 2.59 | 28% | 18% | 39% | 4% | 11% | 100% |

Subset answered by all six systems (150 questions, 50 per language):

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| base | 150 | 2.15 | 21% | 9% | 47% | 4% | 19% | 100% |
| medbot_old | 150 | 2.65 | 29% | 21% | 39% | 5% | 5% | 100% |
| medbot_new | 150 | 2.53 | 25% | 19% | 39% | 5% | 12% | 100% |
| medbot_new (768 tok) | 150 | 2.52 | 27% | 17% | 39% | 5% | 13% | 100% |
| saluki | 150 | 2.93 | 40% | 15% | 33% | 1% | 12% | 100% |
| lingsante | 150 | 3.76 | 65% | 11% | 21% | 1% | 3% | 100% |

By language on that subset (score 1-5, mean of judges):

| system | EN | RU | KK |
|---|---|---|---|
| base | 3.12 | 2.18 | 1.14 |
| medbot_old | 3.18 | 2.21 | 2.55 |
| medbot_new | 3.07 | 2.27 | 2.25 |
| medbot_new (768 tok) | 3.09 | 2.32 | 2.14 |
| saluki | 3.59 | 3.29 | 1.92 |
| lingsante | 4.63 | 4.22 | 2.44 |
