"""Effect of the rare-name post-filter (medqa/names.py) on saved test answers — no generation, CPU only.

    .venv\Scripts\python.exe scripts\name_fix_report.py   # -> results/harness/name_fix.md

Takes the saved answers (samples_medquad_heldout_*.jsonl) of each model, applies fix_names(question, answer) and
recomputes corpus chrF (sacrebleu, as lm-eval). The original result files are not changed.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import sacrebleu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
H = ROOT / "results" / "harness"
MODELS = ["medbot_old", "medbot_plus_A", "medbot_plus_B"]


def main() -> None:
    from medqa.names import doc_freq, fix_names, frequent_stems

    rows = ["| модель | язык | chrF до | chrF после | ответов изменено | замен |", "|---|---|---|---|---|---|"]
    examples = []
    for m in MODELS:
        for lang in ("en", "ru", "kk"):
            files = sorted(glob.glob(str(H / m / "*" / f"samples_medquad_heldout_{lang}_*.jsonl")))
            if not files:
                continue
            freq, stems = doc_freq(lang), frequent_stems(lang)
            refs, before, after, n_ans, n_sub = [], [], [], 0, 0
            for line in open(files[-1], encoding="utf-8"):
                s = json.loads(line)
                ref, ans = s["chrf"]
                fixed, ch = fix_names(s["doc"]["q"], ans, lang, freq, stems)
                refs.append(ref); before.append(ans); after.append(fixed)
                n_ans += bool(ch); n_sub += len(ch)
                for old, new in ch:
                    examples.append((m, lang, s["doc"]["row"], old, new, s["doc"]["q"]))
            c0 = sacrebleu.corpus_chrf(before, [refs]).score
            c1 = sacrebleu.corpus_chrf(after, [refs]).score
            rows.append(f"| {m} | {lang} | {c0:.2f} | {c1:.2f} | {n_ans} / {len(refs)} | {n_sub} |")
    lines = ["# Пост-фильтр редких названий (medqa/names.py) на сохранённых ответах теста", "",
             "Ответы не генерировались заново: к сохранённым ответам применён fix_names(вопрос, ответ).", "", *rows,
             "", "## Все замены (модель, язык, строка: было → стало | вопрос)", ""]
    lines += [f"- {m} {lang} {r}: {o} → {n} | {q}" for m, lang, r, o, n, q in examples]
    (H / "name_fix.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(rows))
    print(len(examples), "replacements")


if __name__ == "__main__":
    main()
