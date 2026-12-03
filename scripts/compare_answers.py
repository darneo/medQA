"""Side by side answers of two saved harness runs (lm-eval samples), with per-answer chrF.

    python scripts/compare_answers.py medbot_plus_A medbot_raft_rag2rr05 > results/harness/compare_A_vs_raft_rr05.md
Tasks are matched by language and doc_id (same 150 held-out questions). Nothing is regenerated.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

from sacrebleu.metrics import CHRF

ROOT = Path(__file__).resolve().parent.parent
chrf = CHRF()


def load(run: str, lang: str) -> dict[str, dict]:
    f = glob.glob(str(ROOT / "results" / "harness" / run / "*" / f"samples_*_{lang}_*.jsonl"))[0]
    return {r["doc_id"] if isinstance(r["doc_id"], str) else str(r["doc_id"]): r
            for r in map(json.loads, open(f, encoding="utf-8"))}


def main() -> None:
    a_run, b_run = sys.argv[1], sys.argv[2]
    print(f"# {a_run} vs {b_run}\n\nchrF per answer (sacrebleu sentence chrF). "
          f"'context' = the prompt had retrieved passages (reranker threshold may drop them).\n")
    for lang in ("en", "ru", "kk"):
        A, B = load(a_run, lang), load(b_run, lang)
        rows = []
        for i in A:
            ref = A[i]["doc"]["ref"]
            a, b = A[i]["filtered_resps"][0], B[i]["filtered_resps"][0]
            ctx = "Below is reference" in B[i]["doc"].get("system", "") or "[1]" in B[i]["doc"].get("system", "")
            rows.append((chrf.sentence_score(b, [ref]).score - chrf.sentence_score(a, [ref]).score, i, a, b, ref, ctx))
        rows.sort()
        wins = sum(d > 0 for d, *_ in rows)
        print(f"\n## {lang.upper()}: {b_run} better in {wins}/{len(rows)}, "
              f"with context {sum(r[5] for r in rows)}/{len(rows)}\n")
        for d, i, a, b, ref, ctx in rows:
            q = A[i]["doc"]["q"]
            print(f"### [{lang} {i}] {q}\n\nΔchrF {d:+.1f} · context: {'yes' if ctx else 'no'}\n")
            print(f"**Reference:** {ref}\n\n**{a_run}:** {a}\n\n**{b_run}:** {b}\n\n---")


if __name__ == "__main__":
    main()
