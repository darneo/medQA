"""chrF on the 150 test rows split by whether the disease (focus) appeared in training with another question type.

    .venv\Scripts\python.exe scripts\seen_focus_report.py   # -> results/harness/seen_focus.md

seen_focus comes from harness/tasks/medquad/utils.heldout_rows (stored in every sample's doc). Corpus chrF via
sacrebleu, the same aggregation lm-eval uses for the "chrf" metric, so the "all" column matches results_*.json.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import sacrebleu

ROOT = Path(__file__).resolve().parent.parent
H = ROOT / "results" / "harness"
MODELS = ["base", "medbot_old", "medbot_plus_A", "medbot_plus_B"]


def latest(model: str, lang: str) -> Path | None:
    files = sorted(glob.glob(str(H / model / "*" / f"samples_medquad_heldout_{lang}_*.jsonl")))
    return Path(files[-1]) if files else None


def chrf(pairs):
    return sacrebleu.corpus_chrf([a for _, a in pairs], [[r for r, _ in pairs]]).score if pairs else float("nan")


def main() -> None:
    lines = ["# chrF: болезнь встречалась в обучении (seen) или нет (unseen)", "",
             "Тест: 150 строк × язык. seen — болезнь (focus) была в обучении с вопросом другого типа; unseen — нет.",
             "Корпусный chrF (sacrebleu), столбец «все» совпадает с results_*.json. Источник: samples_medquad_heldout_*.", "",
             "| модель | язык | все | seen | unseen | n seen / unseen |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        for lang in ("en", "ru", "kk"):
            f = latest(m, lang)
            if not f:
                continue
            seen, unseen = [], []
            for line in f.open(encoding="utf-8"):
                s = json.loads(line)
                (seen if s["doc"]["seen_focus"] else unseen).append(tuple(s["chrf"]))
            lines.append(f"| {m} | {lang} | {chrf(seen + unseen):.2f} | {chrf(seen):.2f} | {chrf(unseen):.2f} "
                         f"| {len(seen)} / {len(unseen)} |")
    out = H / "seen_focus.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
