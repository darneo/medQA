"""LLM data augmentation for medbot (training rows only; held-out / test rows are never sent).

    .venv\\Scripts\\python.exe scripts\\llm_augment.py paraphrase   # Gemini 3.5 Flash-Lite: 1 paraphrase per question, EN/RU/KK
    .venv\\Scripts\\python.exe scripts\\llm_augment.py translate    # Gemma 4 31B: re-translate NIH answers EN -> RU, KK
    .venv\\Scripts\\python.exe scripts\\llm_augment.py check        # Gemini 3.5 Flash-Lite: accept / reject translations
    .venv\\Scripts\\python.exe scripts\\llm_augment.py stats

Paraphrases: Gemini 3.5 Flash-Lite; translations: Gemma 4 31B (better Kazakh). Free tier; the Gemma 4 API was overloaded; Gemini 3.5 Flash allows only 5 req/min).
The first few hundred items were written by Gemini 3.5 Flash / Gemma 4 31B (field "model"). Checker: Gemini 3.5
Flash-Lite. Cached in data/augment/*.jsonl (resumable).
Outputs used by scripts/train_more.py --data aug:
  data/augment/paraphrases.jsonl            {"row", "lang", "paraphrases": [..]}
  data/augment/translations.jsonl           {"row", "lang", "answer"}
  data/augment/translations_checked.jsonl   {"row", "lang", "accept", "reason"}
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data" / "augment"
WRITER = "gemini-3.5-flash-lite"  # Gemma 4 API was overloaded (503); Flash-Lite is fast and free (user chose Gemini)
TRANSLATOR = os.environ.get("TRANSLATOR", "gemma-4-31b-it")  # better Kazakh than Flash-Lite in our check; slow when its API is overloaded
PARA_MODEL = os.environ.get("PARA_MODEL", WRITER)  # free tier: 500 requests / day per model
PARA_BATCH = int(os.environ.get("PARA_BATCH", "20"))
JUDGE = os.environ.get("CHECK_MODEL", "gemini-3.5-flash-lite")  # checks translations (free tier: Flash allows only 5 requests / min)
LANG = {"en": "English", "ru": "Russian", "kk": "Kazakh"}
N_TRANSLATE = int(os.environ.get("N_TRANSLATE", "1500"))  # training rows per language to re-translate
MAX_ANSWER_CHARS = 1500     # skip very long answers (cost / truncation)
_lock = threading.Lock()
QUOTA = {"day": False}
RPM = float(os.environ.get("RPM", "0"))  # client-side throttle, e.g. RPM=5 for gemini-4-hydrogen (free tier: 5 req / min)
_next = [0.0]


def key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith(os.environ.get("KEY_NAME", "GEMINI_API_KEY") + "="):  # KEY_NAME=GEMINI_API_KEY_2: second key
            return line.split("=", 1)[1].strip()
    raise SystemExit("GEMINI_API_KEY missing in .env")


def call(model: str, prompt: str, json_mode: bool = False, temperature: float = 0.2) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"temperature": temperature}}
    if json_mode and model.startswith("gemini"):
        body["generationConfig"]["responseMimeType"] = "application/json"
    for attempt in range(10):
        if RPM:
            with _lock:
                wait = _next[0] - time.time()
                _next[0] = max(_next[0], time.time()) + 60 / RPM
            if wait > 0:
                time.sleep(wait)
        try:
            r = requests.post(url, json=body, headers={"x-goog-api-key": key()}, timeout=300)
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 200:
            parts = r.json()["candidates"][0]["content"].get("parts", [])
            return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        if r.status_code == 429 and "per day limit exceeded" in r.text:
            QUOTA["day"] = True  # daily quota of the free tier is used up: stop, rerun after the reset (resumable)
            raise RuntimeError("daily quota reached")
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(15 * (attempt + 1), 120))
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError("too many retries")


def parse_json(text: str):
    a, b = min([i for i in (text.find("["), text.find("{")) if i >= 0]), max(text.rfind("]"), text.rfind("}"))
    return json.loads(text[a:b + 1])


def done_keys(path: Path, fields) -> set:
    if not path.exists():
        return set()
    out = set()
    for line in path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
            out.add(tuple(r[f] for f in fields))
        except Exception:  # noqa: BLE001
            pass
    return out


def append(path: Path, recs: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_parallel(jobs, fn, workers: int, label: str) -> None:
    n, t0 = 0, time.time()

    def guarded(j):
        if QUOTA["day"]:
            return  # daily quota used up: leave the rest for the next run
        fn(j)

    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(guarded, j) for j in jobs]
        for f in as_completed(futs):
            n += 1
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                print(f"  {label} job failed: {e}", flush=True)
            if n % 20 == 0:
                print(f"  {label}: {n}/{len(jobs)} jobs, {(time.time() - t0) / 60:.0f} min", flush=True)


def train_rows():
    from train_more import splits

    df, train, _, _ = splits()
    return df, train


PARA_PROMPT = """You rewrite consumer health questions for data augmentation.
Rewrite EACH question below in {lang} in a different, natural way a patient might ask it: change the wording and word
order, keep exactly the same meaning and question type (symptoms stay symptoms, treatment stays treatment, etc.), keep
the disease / gene names exactly as written. Do not answer the questions.
Return ONLY a JSON array of {n} strings, in the same order.

Questions:
{items}"""


def paraphrase() -> None:
    from medqa.data import col

    df, rows = train_rows()
    path = OUT / "paraphrases.jsonl"
    done = done_keys(path, ("row", "lang"))
    jobs = []
    for lang in ("kk", "ru", "en"):  # Kazakh first: weakest language
        todo = [r for r in rows if (r, lang) not in done]
        for i in range(0, len(todo), PARA_BATCH):
            jobs.append((lang, todo[i:i + PARA_BATCH]))
    print(f"paraphrase: {sum(len(b) for _, b in jobs)} questions in {len(jobs)} requests", flush=True)

    def fn(job):
        lang, batch = job
        qs = [df[col("question", lang)][r] for r in batch]
        items = "\n".join(f"{k + 1}. {q}" for k, q in enumerate(qs))
        out = parse_json(call(PARA_MODEL, PARA_PROMPT.format(lang=LANG[lang], n=len(qs), items=items), json_mode=True, temperature=0.7))
        if not isinstance(out, list) or len(out) != len(qs):
            raise ValueError(f"bad length {len(out) if isinstance(out, list) else type(out)}")
        append(path, [{"row": int(r), "lang": lang, "paraphrases": [str(p)], "model": PARA_MODEL} for r, p in zip(batch, out)])

    run_parallel(jobs, fn, workers=6, label="paraphrase")


TR_PROMPT = """Translate this medical text from English into {lang}. It is an answer from the US National Institutes of
Health for patients. Requirements: faithful and complete (do not add, drop or change any fact, number, gene or disease
name); natural, correct {lang} medical language as a native-speaking doctor would write; keep lists and line breaks;
keep gene and protein names (e.g. BRCA1, FBN1) in Latin letters; write other medical terms and their
abbreviations the way {lang} medical texts do. Output ONLY the translation.

Text:
{text}"""


def translate_rows(df, rows):
    rng = random.Random(42)
    cand = [r for r in rows if len(df["answer"][r]) <= MAX_ANSWER_CHARS]
    rng.shuffle(cand)
    return cand[:N_TRANSLATE]


def translate() -> None:
    df, rows = train_rows()
    sel = translate_rows(df, rows)
    path = OUT / "translations.jsonl"
    done = done_keys(path, ("row", "lang"))
    langs = os.environ.get("TR_LANGS", "kk,ru").split(",")
    jobs = [(r, lang) for lang in langs for r in sel if (r, lang) not in done]
    if os.environ.get("TR_REVERSE"):  # a second worker starts from the end, so it does not repeat the first one's rows
        jobs.reverse()
    print(f"translate: {len(jobs)} answers", flush=True)

    def fn(job):
        r, lang = job
        txt = call(TRANSLATOR, TR_PROMPT.format(lang=LANG[lang], text=df["answer"][r]))
        if len(txt) < 0.4 * len(df["answer"][r]):
            raise ValueError("translation too short")
        append(path, [{"row": int(r), "lang": lang, "answer": txt, "model": TRANSLATOR}])

    run_parallel(jobs, fn, workers=int(os.environ.get("WORKERS", "8")), label="translate")


CHECK_PROMPT = """You are a strict bilingual medical reviewer. For each item compare the {lang} translation with the
English original. ACCEPT only if the translation is complete and faithful (no added, missing or changed facts, numbers,
gene or disease names) and is fluent, grammatical {lang}. Otherwise REJECT.
Return ONLY JSON: {{"<id>": {{"accept": true/false, "reason": "<short>"}}, ...}}

{items}"""


def check() -> None:
    from medqa.data import load_dataset

    df = load_dataset()
    tr = [json.loads(l) for l in (OUT / "translations.jsonl").open(encoding="utf-8")]
    path = OUT / "translations_checked.jsonl"
    done = done_keys(path, ("row", "lang"))
    todo = [t for t in tr if (t["row"], t["lang"]) not in done]
    jobs = []
    for lang in os.environ.get("CHECK_LANGS", "kk").split(","):  # RU translations are not used (user, 2026-12-01)
        lt = [t for t in todo if t["lang"] == lang]
        for i in range(0, len(lt), 5):
            jobs.append((lang, lt[i:i + 5]))
    print(f"check: {len(todo)} translations in {len(jobs)} requests", flush=True)

    def fn(job):
        lang, batch = job
        items = "\n\n".join(f"### id {k}\nENGLISH:\n{df['answer'][t['row']]}\n{LANG[lang].upper()}:\n{t['answer']}"
                            for k, t in enumerate(batch))
        res = parse_json(call(JUDGE, CHECK_PROMPT.format(lang=LANG[lang], items=items), json_mode=True, temperature=0))
        recs = []
        for k, t in enumerate(batch):
            g = res.get(str(k)) or res.get(f"id {k}") or {}
            recs.append({"row": t["row"], "lang": lang, "accept": bool(g.get("accept")), "reason": g.get("reason", ""), "model": JUDGE})
        append(path, recs)

    run_parallel(jobs, fn, workers=6, label="check")


def stats() -> None:
    for name in ("paraphrases", "translations", "translations_checked"):
        f = OUT / f"{name}.jsonl"
        if not f.exists():
            print(name, "—")
            continue
        recs = [json.loads(l) for l in f.open(encoding="utf-8")]
        by = {}
        for r in recs:
            by.setdefault(r["lang"], []).append(r)
        line = ", ".join(f"{l}: {len(v)}" for l, v in sorted(by.items()))
        if name == "translations_checked":
            line += " | accepted " + ", ".join(f"{l}: {sum(r['accept'] for r in v) / len(v):.0%}"
                                                for l, v in sorted(by.items()))
        print(name, line)


if __name__ == "__main__":
    {"paraphrase": paraphrase, "translate": translate, "check": check, "stats": stats}[sys.argv[1]]()
