"""Share of test answers with an invented number: a number found neither in the reference answer, the question nor
the prompt's context (same rule as the DPO pairs, scripts/dpo.py). Reads saved lm-eval samples, regenerates nothing.

    python scripts/invented_numbers.py medbot_plus_A medbot_raft medbot_raft_rag2same ... > results/harness/invented_numbers.md
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from dpo import numbers  # noqa: E402

INHERIT = re.compile(r"inherit|наслед|тұқым", re.I)


def invented(r: dict) -> list[str]:
    d = r["doc"]
    allowed = numbers(d["ref"]) | numbers(d["q"]) | numbers(d.get("system", ""))
    out = sorted(numbers(r["filtered_resps"][0]) - allowed)
    return [x for x in out if not (x.replace(".", "").isdigit() and float(x) < 4)
            and not (INHERIT.search(d["q"]) and x in ("25", "50", "75"))]


def main() -> None:
    print("| run | EN | RU | KK | all |\n|---|---|---|---|---|")
    for run in sys.argv[1:]:
        cells, tot, n_all = [], 0, 0
        for lang in ("en", "ru", "kk"):
            f = glob.glob(str(ROOT / "results" / "harness" / run / "*" / f"samples_medquad_heldout*_{lang}_*.jsonl"))
            if not f:
                cells.append("—"); continue
            rows = [json.loads(x) for x in open(sorted(f)[-1], encoding="utf-8")]
            k = sum(bool(invented(r)) for r in rows)
            cells.append(f"{k}/{len(rows)} ({k / len(rows):.0%})")
            tot += k; n_all += len(rows)
        print(f"| {run} | " + " | ".join(cells) + f" | {tot / max(n_all, 1):.1%} |")


if __name__ == "__main__":
    main()
