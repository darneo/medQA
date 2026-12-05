# LLM judges: DPO v2 vs RAFT (both with RAG v2) and medbot_plus_A without RAG (450 test questions)

DPO v2 = RAFT further trained with DPO against answers with invented numbers (scripts/dpo.py). RAG v2: same-language search, the question's own answer removed. Blind: the three answers of one question in one prompt under random letters. Judges: gemini-3.5-flash-lite, gemini-3.1-flash-lite. Script: `scripts/llm_judge.py dpo`.

## Judge gemini-3.5-flash-lite (443 questions)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| medbot_plus_A | 443 | 3.01 | 32% | 26% | 37% | 2% | 3% | 100% |
| medbot_raft+rag2 | 443 | 3.21 | 36% | 29% | 29% | 2% | 4% | 100% |
| medbot_dpo2+rag2 | 443 | 3.06 | 33% | 30% | 30% | 1% | 6% | 100% |

| lang | system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| en | medbot_plus_A | 145 | 3.77 | 56% | 21% | 23% | 1% | 0% | 100% |
| en | medbot_raft+rag2 | 145 | 3.83 | 52% | 30% | 18% | 1% | 0% | 100% |
| en | medbot_dpo2+rag2 | 145 | 3.80 | 57% | 22% | 19% | 1% | 1% | 100% |
| kk | medbot_plus_A | 150 | 2.47 | 14% | 35% | 41% | 3% | 7% | 100% |
| kk | medbot_raft+rag2 | 150 | 2.91 | 27% | 34% | 27% | 4% | 8% | 100% |
| kk | medbot_dpo2+rag2 | 150 | 2.52 | 16% | 37% | 28% | 3% | 16% | 100% |
| ru | medbot_plus_A | 148 | 2.82 | 26% | 22% | 47% | 2% | 3% | 100% |
| ru | medbot_raft+rag2 | 148 | 2.91 | 30% | 23% | 41% | 3% | 3% | 100% |
| ru | medbot_dpo2+rag2 | 148 | 2.88 | 25% | 30% | 43% | 0% | 2% | 100% |

- score medbot_dpo2+rag2 − medbot_raft+rag2: **-0.15** [-0.30, -0.01] (n = 443)
- score medbot_dpo2+rag2 − medbot_plus_A: **+0.05** [-0.10, +0.20] (n = 443)
- hallucination share medbot_dpo2+rag2 − medbot_raft+rag2: **+1.4%** [-2.7%, +5.4%]
- hallucination share medbot_dpo2+rag2 − medbot_plus_A: **-7.0%** [-12.0%, -2.0%]

## Judge gemini-3.1-flash-lite (450 questions)

| system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|
| medbot_plus_A | 450 | 2.58 | 17% | 28% | 50% | 2% | 3% | 100% |
| medbot_raft+rag2 | 450 | 2.79 | 23% | 31% | 39% | 2% | 5% | 100% |
| medbot_dpo2+rag2 | 450 | 2.70 | 19% | 32% | 43% | 1% | 6% | 100% |

| lang | system | n | score (1-5) | correct | partially correct | hallucination | off-topic / evasive | degenerate | lang ok |
|---|---|---|---|---|---|---|---|---|---|
| en | medbot_plus_A | 150 | 3.07 | 27% | 33% | 37% | 3% | 0% | 100% |
| en | medbot_raft+rag2 | 150 | 3.21 | 31% | 33% | 34% | 2% | 0% | 100% |
| en | medbot_dpo2+rag2 | 150 | 3.34 | 36% | 31% | 30% | 2% | 1% | 100% |
| kk | medbot_plus_A | 150 | 2.21 | 9% | 29% | 54% | 1% | 7% | 100% |
| kk | medbot_raft+rag2 | 150 | 2.62 | 19% | 36% | 31% | 2% | 12% | 100% |
| kk | medbot_dpo2+rag2 | 150 | 2.26 | 8% | 36% | 41% | 0% | 15% | 100% |
| ru | medbot_plus_A | 150 | 2.45 | 15% | 23% | 59% | 1% | 1% | 100% |
| ru | medbot_raft+rag2 | 150 | 2.55 | 18% | 23% | 53% | 3% | 3% | 100% |
| ru | medbot_dpo2+rag2 | 150 | 2.49 | 12% | 27% | 59% | 1% | 1% | 100% |

- score medbot_dpo2+rag2 − medbot_raft+rag2: **-0.10** [-0.26, +0.05] (n = 450)
- score medbot_dpo2+rag2 − medbot_plus_A: **+0.12** [-0.03, +0.27] (n = 450)
- hallucination share medbot_dpo2+rag2 − medbot_raft+rag2: **+4.0%** [-1.3%, +9.6%]
- hallucination share medbot_dpo2+rag2 − medbot_plus_A: **-6.9%** [-12.7%, -0.9%]

