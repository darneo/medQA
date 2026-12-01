# LLM judges: medbot_old vs medbot_plus_A vs medbot_plus_B (450 test questions)

Blind: the three answers of one question in one prompt under random letters. Judges: gemini-3.5-flash-lite, gemini-3.1-flash-lite, gemma-4-31b-it. Script: `scripts/llm_judge.py plus`.

## Judge gemini-3.5-flash-lite (450 questions)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| medbot_old | 450 | 2.97 | 33% | 24% | 35% | 2% | 5% | 100% |
| medbot_plus_A | 450 | 3.00 | 32% | 26% | 37% | 3% | 3% | 100% |
| medbot_plus_B | 450 | 3.03 | 34% | 24% | 36% | 3% | 2% | 100% |

| lang | system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| en | medbot_old | 150 | 3.67 | 56% | 16% | 25% | 2% | 1% | 100% |
| en | medbot_plus_A | 150 | 3.63 | 50% | 22% | 25% | 3% | 1% | 100% |
| en | medbot_plus_B | 150 | 3.64 | 51% | 20% | 26% | 3% | 1% | 100% |
| kk | medbot_old | 150 | 2.44 | 16% | 33% | 38% | 3% | 10% | 100% |
| kk | medbot_plus_A | 150 | 2.53 | 18% | 31% | 43% | 3% | 6% | 100% |
| kk | medbot_plus_B | 150 | 2.60 | 22% | 29% | 39% | 4% | 7% | 100% |
| ru | medbot_old | 150 | 2.81 | 28% | 24% | 41% | 2% | 5% | 100% |
| ru | medbot_plus_A | 150 | 2.83 | 27% | 26% | 43% | 3% | 1% | 100% |
| ru | medbot_plus_B | 150 | 2.85 | 30% | 23% | 45% | 3% | 0% | 100% |

- score medbot_plus_A − medbot_old: **+0.02** [-0.09, +0.13] (n = 450)
- score medbot_plus_B − medbot_old: **+0.06** [-0.07, +0.19] (n = 450)

## Judge gemini-3.1-flash-lite (450 questions)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| medbot_old | 450 | 2.55 | 18% | 26% | 48% | 3% | 5% | 100% |
| medbot_plus_A | 450 | 2.54 | 18% | 24% | 52% | 2% | 4% | 100% |
| medbot_plus_B | 450 | 2.62 | 20% | 25% | 51% | 2% | 3% | 100% |

| lang | system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| en | medbot_old | 150 | 3.13 | 31% | 27% | 37% | 4% | 1% | 100% |
| en | medbot_plus_A | 150 | 3.13 | 32% | 23% | 40% | 4% | 1% | 100% |
| en | medbot_plus_B | 150 | 3.17 | 32% | 26% | 39% | 2% | 1% | 100% |
| kk | medbot_old | 150 | 2.11 | 9% | 27% | 51% | 3% | 11% | 100% |
| kk | medbot_plus_A | 150 | 2.09 | 7% | 25% | 57% | 2% | 9% | 100% |
| kk | medbot_plus_B | 150 | 2.28 | 13% | 25% | 53% | 2% | 7% | 100% |
| ru | medbot_old | 150 | 2.41 | 16% | 23% | 57% | 1% | 3% | 100% |
| ru | medbot_plus_A | 150 | 2.41 | 16% | 22% | 59% | 1% | 1% | 100% |
| ru | medbot_plus_B | 150 | 2.41 | 15% | 24% | 59% | 1% | 1% | 100% |

- score medbot_plus_A − medbot_old: **-0.01** [-0.12, +0.11] (n = 450)
- score medbot_plus_B − medbot_old: **+0.07** [-0.06, +0.21] (n = 450)

## Judge gemma-4-31b-it (404 questions)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| medbot_old | 404 | 2.15 | 18% | 13% | 55% | 3% | 11% | 100% |
| medbot_plus_A | 404 | 2.18 | 19% | 11% | 59% | 3% | 8% | 100% |
| medbot_plus_B | 404 | 2.21 | 21% | 11% | 59% | 3% | 7% | 100% |

| lang | system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| en | medbot_old | 122 | 2.77 | 32% | 13% | 49% | 3% | 2% | 100% |
| en | medbot_plus_A | 122 | 2.71 | 30% | 15% | 51% | 4% | 1% | 100% |
| en | medbot_plus_B | 122 | 2.73 | 33% | 13% | 50% | 2% | 2% | 100% |
| kk | medbot_old | 139 | 1.73 | 9% | 14% | 53% | 4% | 20% | 100% |
| kk | medbot_plus_A | 139 | 1.84 | 12% | 13% | 54% | 3% | 19% | 100% |
| kk | medbot_plus_B | 139 | 1.87 | 14% | 9% | 58% | 4% | 15% | 100% |
| ru | medbot_old | 143 | 2.01 | 14% | 13% | 62% | 2% | 8% | 100% |
| ru | medbot_plus_A | 143 | 2.06 | 17% | 6% | 70% | 2% | 5% | 100% |
| ru | medbot_plus_B | 143 | 2.09 | 17% | 10% | 69% | 2% | 3% | 100% |

- score medbot_plus_A − medbot_old: **+0.04** [-0.08, +0.16] (n = 404)
- score medbot_plus_B − medbot_old: **+0.06** [-0.08, +0.20] (n = 404)

