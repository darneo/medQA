# LLM judges: medbot_old vs medbot_plus_A vs medbot_plus_B (450 test questions)

Blind: the three answers of one question in one prompt under random letters. Judges: gemma-4-31b-it, gemini-3.1-flash-lite. Script: `scripts/llm_judge.py plus`.

## Judge gemma-4-31b-it (79 questions)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| medbot_old | 79 | 2.94 | 35% | 14% | 47% | 3% | 1% | 100% |
| medbot_plus_A | 79 | 2.77 | 32% | 14% | 49% | 4% | 1% | 100% |
| medbot_plus_B | 79 | 2.56 | 30% | 10% | 54% | 4% | 1% | 100% |

| lang | system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| en | medbot_old | 79 | 2.94 | 35% | 14% | 47% | 3% | 1% | 100% |
| en | medbot_plus_A | 79 | 2.77 | 32% | 14% | 49% | 4% | 1% | 100% |
| en | medbot_plus_B | 79 | 2.56 | 30% | 10% | 54% | 4% | 1% | 100% |

- score medbot_plus_A − medbot_old: **-0.16** [-0.48, +0.14] (n = 79)
- score medbot_plus_B − medbot_old: **-0.38** [-0.71, -0.05] (n = 79)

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

