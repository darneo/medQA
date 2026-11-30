"""Grounded QA generation: new, narrower question-answer pairs taken from the NIH answer texts themselves.

    .venv\\Scripts\\python.exe scripts\\grounded_qa.py generate     # LLM writes questions, answers are copied from the text
    .venv\\Scripts\\python.exe scripts\\grounded_qa.py stats

For each source text (training rows only) the LLM writes up to N_PAIRS questions whose answer is stated in the text and
returns, as the answer, the sentences copied from that text. No new facts: every answer is checked programmatically
(share of answer words that occur in the source text, field "support"); pairs with support < MIN_SUPPORT are dropped
by `load()`. Leakage guard: training rows only (same split as scripts/train_more.py) and, in addition, no row whose
focus (disease / topic) appears among the 150 test rows.

Env: GQA_MODEL (default gemini-3.5-flash-lite), GQA_ROWS (source rows, default 2000), GQA_LANGS (default kk,ru,en),
GQA_WORKERS (default 4). Output (resumable): data/grounded/qa.jsonl
  {"row", "lang", "focus", "pairs": [{"question", "answer", "support"}], "model"}
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from llm_augment import LANG, append, call, done_keys, parse_json, run_parallel  # noqa: E402

OUT = ROOT / "data" / "grounded"
PATH = OUT / "qa.jsonl"
MODEL = os.environ.get("GQA_MODEL", "gemini-3.5-flash-lite")
N_ROWS = int(os.environ.get("GQA_ROWS", "2000"))
LANGS = os.environ.get("GQA_LANGS", "kk,ru,en").split(",")
WORKERS = int(os.environ.get("GQA_WORKERS", "4"))
N_PAIRS = 4
MIN_CHARS, MAX_CHARS = 400, 3000   # short texts hold one fact (nothing new to ask); very long ones are costly
MIN_SUPPORT = 0.9

PROMPT = """You create training data for a medical question-answering model from a trusted text (US National Institutes
of Health, in {lang}). The original question for this text was: "{question}"

Write up to {n} NEW questions in {lang} that a patient might ask and that this text answers. Rules:
- each question must be different from the original question and from each other, and be narrower (one specific fact:
  a symptom, cause, test, treatment, risk, number, inheritance, prognosis, ...);
- name the disease / topic in the question, so it makes sense on its own;
- the answer must be COPIED from the text: one to three complete sentences, word for word, no changes, no added words;
- skip a question rather than answer it with anything not in the text.
Return ONLY a JSON array: [{{"question": "...", "answer": "..."}}, ...]

Text:
{text}"""

COL = {"en": ("question", "answer"), "ru": ("question_ru", "answer_ru"), "kk": ("question_kk", "answer_kk")}


def words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def support(answer: str, text: str) -> float:
    """Share of the answer's words that occur in the source text (1.0 = fully extractive)."""
    a, t = words(answer), set(words(text))
    return sum(w in t for w in a) / len(a) if a else 0.0


def source_rows():
    from train_more import splits

    df, train, _, test = splits()
    test_foci = {df["focus"][r] for r in test}
    rows = [r for r in train if df["focus"][r] not in test_foci and MIN_CHARS <= len(df["answer"][r]) <= MAX_CHARS]
    random.Random(7).shuffle(rows)
    return df, rows[:N_ROWS], len(test_foci)


def generate() -> None:
    df, rows, n_foci = source_rows()
    done = done_keys(PATH, ("row", "lang"))
    jobs = [(r, lang) for lang in LANGS for r in rows if (r, lang) not in done]
    print(f"grounded QA: {len(rows)} source rows (test foci excluded: {n_foci}), {len(jobs)} requests, {MODEL}",
          flush=True)

    def fn(job):
        r, lang = job
        qc, ac = COL[lang]
        text = df[ac][r]
        out = parse_json(call(MODEL, PROMPT.format(lang=LANG[lang], question=df[qc][r], n=N_PAIRS, text=text),
                              json_mode=True, temperature=0.4))
        pairs = [{"question": str(p["question"]).strip(), "answer": str(p["answer"]).strip(),
                  "support": round(support(str(p["answer"]), text), 3)}
                 for p in out if isinstance(p, dict) and p.get("question") and p.get("answer")]
        OUT.mkdir(parents=True, exist_ok=True)
        append(PATH, [{"row": int(r), "lang": lang, "focus": df["focus"][r], "pairs": pairs, "model": MODEL}])

    run_parallel(jobs, fn, workers=WORKERS, label="grounded")


def load(min_support: float = MIN_SUPPORT) -> list[dict]:
    """Accepted pairs as flat records {"row", "lang", "question", "answer"} (for training)."""
    if not PATH.exists():
        return []
    out = []
    for line in PATH.open(encoding="utf-8"):
        rec = json.loads(line)
        for p in rec["pairs"]:
            if p["support"] >= min_support and len(words(p["answer"])) >= 5:
                out.append({"row": rec["row"], "lang": rec["lang"], "question": p["question"], "answer": p["answer"]})
    return out


def stats() -> None:
    if not PATH.exists():
        print("no data yet")
        return
    recs = [json.loads(l) for l in PATH.open(encoding="utf-8")]
    for lang in LANGS:
        rs = [r for r in recs if r["lang"] == lang]
        ps = [p for r in rs for p in r["pairs"]]
        ok = [p for p in ps if p["support"] >= MIN_SUPPORT]
        print(f"{lang}: {len(rs)} texts, {len(ps)} pairs, accepted {len(ok)} ({len(ok) / max(len(ps), 1):.0%})")


if __name__ == "__main__":
    {"generate": generate, "stats": stats}[sys.argv[1]]()
