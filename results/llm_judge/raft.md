# LLM judges: RAFT vs medbot_plus_A, same RAG v2 context (450 test questions)

RAG v2: same-language hybrid search (BM25 + bge-m3), the question's own answer removed from the context. Blind: the three answers of one question in one prompt under random letters. Judges: gemini-3.5-flash-lite, gemini-3.1-flash-lite, gemma-4-31b-it. Script: `scripts/llm_judge.py raft`.

## Judge gemini-3.5-flash-lite (449 questions)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| medbot_plus_A | 448 | 2.98 | 31% | 29% | 34% | 3% | 4% | 100% |
| medbot_plus_A+rag2 | 449 | 3.13 | 33% | 29% | 29% | 3% | 6% | 100% |
| medbot_raft+rag2 | 448 | 3.16 | 35% | 29% | 29% | 2% | 5% | 100% |

| lang | system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| en | medbot_plus_A | 149 | 3.64 | 48% | 26% | 23% | 2% | 0% | 100% |
| en | medbot_plus_A+rag2 | 150 | 3.73 | 49% | 28% | 21% | 2% | 0% | 100% |
| en | medbot_raft+rag2 | 149 | 3.70 | 50% | 26% | 23% | 1% | 0% | 100% |
| kk | medbot_plus_A | 150 | 2.47 | 15% | 35% | 38% | 2% | 9% | 100% |
| kk | medbot_plus_A+rag2 | 150 | 2.81 | 23% | 33% | 27% | 3% | 15% | 100% |
| kk | medbot_raft+rag2 | 150 | 2.91 | 25% | 39% | 24% | 2% | 10% | 100% |
| ru | medbot_plus_A | 149 | 2.84 | 28% | 25% | 40% | 5% | 2% | 100% |
| ru | medbot_plus_A+rag2 | 149 | 2.85 | 28% | 26% | 39% | 3% | 5% | 100% |
| ru | medbot_raft+rag2 | 149 | 2.87 | 30% | 22% | 40% | 3% | 4% | 100% |

- score medbot_plus_A − medbot_plus_A+rag2: **-0.15** [-0.30, +0.01] (n = 448)
- score medbot_raft+rag2 − medbot_plus_A+rag2: **+0.03** [-0.10, +0.17] (n = 448)

## Judge gemini-3.1-flash-lite (450 questions)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| medbot_plus_A | 450 | 2.55 | 19% | 26% | 51% | 2% | 2% | 100% |
| medbot_plus_A+rag2 | 450 | 2.72 | 21% | 28% | 42% | 3% | 6% | 100% |
| medbot_raft+rag2 | 450 | 2.77 | 22% | 28% | 42% | 2% | 5% | 100% |

| lang | system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| en | medbot_plus_A | 150 | 3.15 | 30% | 30% | 37% | 3% | 0% | 100% |
| en | medbot_plus_A+rag2 | 150 | 3.18 | 29% | 33% | 35% | 3% | 1% | 100% |
| en | medbot_raft+rag2 | 150 | 3.26 | 31% | 33% | 33% | 2% | 0% | 100% |
| kk | medbot_plus_A | 150 | 2.16 | 10% | 27% | 55% | 2% | 6% | 100% |
| kk | medbot_plus_A+rag2 | 150 | 2.42 | 16% | 27% | 40% | 3% | 14% | 100% |
| kk | medbot_raft+rag2 | 150 | 2.51 | 15% | 31% | 39% | 3% | 11% | 100% |
| ru | medbot_plus_A | 150 | 2.35 | 17% | 20% | 60% | 2% | 1% | 100% |
| ru | medbot_plus_A+rag2 | 150 | 2.55 | 19% | 23% | 51% | 3% | 4% | 100% |
| ru | medbot_raft+rag2 | 150 | 2.53 | 20% | 19% | 55% | 3% | 3% | 100% |

- score medbot_plus_A − medbot_plus_A+rag2: **-0.16** [-0.32, -0.01] (n = 450)
- score medbot_raft+rag2 − medbot_plus_A+rag2: **+0.05** [-0.09, +0.20] (n = 450)

## Judge gemma-4-31b-it (121 questions)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| medbot_plus_A | 121 | 2.75 | 33% | 15% | 42% | 2% | 8% | 100% |
| medbot_plus_A+rag2 | 121 | 2.54 | 24% | 17% | 50% | 3% | 7% | 100% |
| medbot_raft+rag2 | 121 | 2.54 | 27% | 15% | 45% | 2% | 11% | 100% |

| lang | system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| en | medbot_plus_A | 99 | 2.99 | 39% | 13% | 45% | 2% | 0% | 100% |
| en | medbot_plus_A+rag2 | 99 | 2.60 | 26% | 15% | 54% | 4% | 1% | 100% |
| en | medbot_raft+rag2 | 99 | 2.75 | 31% | 16% | 49% | 2% | 1% | 100% |
| kk | medbot_plus_A | 22 | 1.68 | 5% | 23% | 27% | 0% | 45% | 100% |
| kk | medbot_plus_A+rag2 | 22 | 2.27 | 14% | 23% | 32% | 0% | 32% | 100% |
| kk | medbot_raft+rag2 | 22 | 1.59 | 9% | 9% | 27% | 0% | 55% | 100% |

- score medbot_plus_A − medbot_plus_A+rag2: **+0.21** [-0.08, +0.52] (n = 121)
- score medbot_raft+rag2 − medbot_plus_A+rag2: **+0.00** [-0.29, +0.30] (n = 121)

