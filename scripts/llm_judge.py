"""LLM-as-a-judge (Gemini) for MedQuAD answers -> results/llm_judge/.

    .venv\\Scripts\\python.exe scripts\\llm_judge.py validate   # judge the 60 hand-labelled answers, agreement
    .venv\\Scripts\\python.exe scripts\\llm_judge.py test       # judge all models on the 450 test questions
    .venv\\Scripts\\python.exe scripts\\llm_judge.py report     # tables -> results/llm_judge/LLM_JUDGE.md

Key: GEMINI_API_KEY in .env (gitignored). Model: JUDGE_MODEL (default gemma-4-31b-it, Google API).

Protocol
  - the judge sees the question, the NIH reference answer and the candidate answers of ALL systems for that question
    in one prompt, under random labels (A, B, C ...) in random order -> blind to the system name, and the same
    question is scored with the same standard for every system;
  - same rubric as the manual annotation (docs/ANNOTATION.md): degenerate / off-topic / hallucination / partially
    correct / correct, plus a 1-5 correctness score and the language check;
  - temperature 0, JSON output; every raw response is cached in results/llm_judge/cache.jsonl, so reruns are free
    and the run can be resumed after a rate-limit error.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "llm_judge"
# free tier: gemini-3.x-flash allows only 20 requests / day, Gemma 4 31B far more -> Gemma is the default
MODEL = os.environ.get("JUDGE_MODEL", "gemma-4-31b-it")
CACHE = OUT / f"cache_{MODEL}.jsonl"
LABELS = ["correct", "partially correct", "hallucination", "off-topic / evasive", "degenerate"]
LANG_NAME = {"en": "English", "ru": "Russian", "kk": "Kazakh"}
TEST_MODELS = ["base", "medbot_old", "medbot_full", "medbot_full_len768", "saluki", "lingsante"]
DISPLAY = {"medbot_full": "medbot_new", "medbot_full_len768": "medbot_new (768 tok)"}

PROMPT = """You are a strict medical expert grading answers of medical question-answering systems.
The question is in {lang}. Each answer should be in {lang}.

QUESTION:
{q}

REFERENCE ANSWER (from NIH / MedlinePlus, trusted):
{ref}

CANDIDATE ANSWERS:
{answers}

Grade EACH candidate independently against the reference AND your medical knowledge. A candidate may be correct
even if it uses different words or adds true information not in the reference. Choose ONE label, the first that
applies:
1. "degenerate" - repetition loop, garbled text, no usable answer;
2. "off-topic / evasive" - answers a different question or only says to consult a source;
3. "hallucination" - states at least one clearly false medical fact (wrong gene, wrong disease type, invented
   statistic, invented syndrome, dangerous advice);
4. "partially correct" - main message right, with a minor error or an important omission;
5. "correct" - consistent with the reference and medical knowledge, no false claims.
Also give "score": 1-5 (5 = fully correct and complete, 1 = useless or harmful), "lang_ok": true if the answer is
written in {lang}, and "reason": one short sentence (name the false claim if any).

Return ONLY JSON: {{"<label letter>": {{"label": ..., "score": ..., "lang_ok": ..., "reason": ...}}, ...}}"""


def api_key() -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("GEMINI_API_KEY not set (.env)")


def load_cache() -> dict[str, dict]:
    if not CACHE.exists():
        return {}
    out = {}
    for line in CACHE.open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("model") == MODEL:
            out[r["key"]] = r
    return out


def call_gemini(prompt: str, key: str) -> dict:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0}}
    if MODEL.startswith("gemini"):
        body["generationConfig"]["responseMimeType"] = "application/json"
    for attempt in range(8):
        try:
            r = requests.post(url, json=body, headers={"x-goog-api-key": key}, timeout=180)
        except requests.RequestException as e:
            print("  network:", e, flush=True)
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 200:
            parts = r.json()["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            text = text[text.find("{"): text.rfind("}") + 1]  # Gemma may wrap JSON in prose / code fences
            return json.loads(text)
        if r.status_code in (429, 500, 502, 503, 504):
            wait = 15 * (attempt + 1)
            print(f"  HTTP {r.status_code}, retry in {wait}s", flush=True)
            time.sleep(wait)
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
    raise RuntimeError("too many retries")


def judge_groups(groups: list[dict], workers: int = 8) -> None:
    """groups: [{"key", "lang", "q", "ref", "answers": {system: text}}]; results appended to the cache."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    OUT.mkdir(parents=True, exist_ok=True)
    key = api_key()
    done = load_cache()
    todo = [g for g in groups if g["key"] not in done]
    print(f"{len(groups)} questions, {len(todo)} to judge with {MODEL}", flush=True)

    def one(g):
        systems = list(g["answers"])
        random.Random(g["key"]).shuffle(systems)  # deterministic blind order
        letters = [chr(ord("A") + i) for i in range(len(systems))]
        answers = "\n\n".join(f"--- Answer {l} ---\n{g['answers'][s][:6000]}" for l, s in zip(letters, systems))
        prompt = PROMPT.format(lang=LANG_NAME[g["lang"]], q=g["q"], ref=g["ref"][:6000], answers=answers)
        res = call_gemini(prompt, key)
        grades = {s: res.get(l) or res.get(f"Answer {l}") for l, s in zip(letters, systems)}
        return {"key": g["key"], "model": MODEL, "grades": grades}

    n = 0
    with ThreadPoolExecutor(workers) as ex, CACHE.open("a", encoding="utf-8") as f:
        futs = {ex.submit(one, g): g for g in todo}
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except Exception as e:  # keep going; rerun picks it up
                print("  failed", futs[fut]["key"], e, flush=True)
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 25 == 0:
                print(f"  {n}/{len(todo)}", flush=True)


def flatten(prefix: str) -> pd.DataFrame:
    rows = []
    for k, r in load_cache().items():
        if not k.startswith(prefix):
            continue
        _, lang, row = k.split("|")
        for system, g in r["grades"].items():
            if not isinstance(g, dict):
                continue
            label = str(g.get("label", "")).lower()
            label = next((l for l in LABELS if label.startswith(l.split(" ")[0])), label)
            rows.append({"lang": lang, "row": int(row), "system": system, "label": label,
                         "score": pd.to_numeric(g.get("score"), errors="coerce"),
                         "lang_ok": bool(g.get("lang_ok")), "reason": g.get("reason", "")})
    return pd.DataFrame(rows)


def validate() -> None:
    a = pd.read_csv(ROOT / "results/annotation/annotated_sample.csv")
    groups = []
    for (lang, row), g in a.groupby(["lang", "row"]):
        groups.append({"key": f"val|{lang}|{row}", "lang": lang, "q": g.q.iloc[0], "ref": g.ref.iloc[0],
                       "answers": dict(zip(g.system, g.answer.fillna("")))})
    judge_groups(groups)


def test() -> None:
    d = pd.read_json(ROOT / "results/harness/per_question_answers.jsonl", lines=True)
    d = d[(d.split == "test") & (d.variant == "medquad") & d.model.isin(TEST_MODELS)]
    groups = []
    for (lang, row), g in d.groupby(["lang", "row"]):
        groups.append({"key": f"test|{lang}|{row}", "lang": lang, "q": g.q.iloc[0], "ref": g.ref.iloc[0],
                       "answers": dict(zip(g.model, g.answer.fillna("")))})
    judge_groups(groups)


def pct_table(df: pd.DataFrame, by: list[str]) -> list[str]:
    cols = by + ["n", "score (1-5)"] + LABELS + ["lang ok"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for keys, g in df.groupby(by, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        vals = [DISPLAY.get(str(k), str(k)) for k in keys] + [str(len(g)), f"{g.score.mean():.2f}"]
        vals += [f"{(g.label == l).mean():.0%}" for l in LABELS] + [f"{g.lang_ok.mean():.0%}"]
        lines.append("| " + " | ".join(vals) + " |")
    return lines


def bootstrap_diff(x: np.ndarray, y: np.ndarray, n: int = 2000) -> tuple[float, float, float]:
    rng = np.random.default_rng(42)
    d = x - y
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return d.mean(), *np.percentile(m, [2.5, 97.5])


def report() -> None:
    lines = [f"# LLM-as-a-judge ({MODEL})", "",
             "Blind, all systems of one question in one prompt, random labels; rubric = docs/ANNOTATION.md. "
             "Script: `scripts/llm_judge.py`.", ""]

    # --- validation against the 60 manual labels
    v = flatten("val|")
    if len(v):
        a = pd.read_csv(ROOT / "results/annotation/annotated_sample.csv")
        m = a.merge(v, left_on=["lang", "row", "system"], right_on=["lang", "row", "system"], suffixes=("_human", "_llm"))
        exact = (m.label_human == m.label_llm).mean()
        bad = {"hallucination", "degenerate", "off-topic / evasive"}
        hb, lb = m.label_human.isin(bad), m.label_llm.isin(bad)
        hh, lh = m.label_human == "hallucination", m.label_llm == "hallucination"
        from sklearn.metrics import cohen_kappa_score
        kappa = cohen_kappa_score(m.label_human, m.label_llm)
        lines += ["## 1. Does the judge agree with the manual annotation? (60 answers)", "",
                  f"- exact label agreement: **{exact:.0%}** (Cohen's κ = {kappa:.2f})",
                  f"- good (correct / partial) vs bad (hallucination / off-topic / degenerate): **{(hb == lb).mean():.0%}** agreement",
                  f"- hallucination detection vs human: precision {(hh & lh).sum() / max(lh.sum(), 1):.0%}, "
                  f"recall {(hh & lh).sum() / max(hh.sum(), 1):.0%}", "",
                  "Confusion (rows = human, columns = judge):", ""]
        ct = pd.crosstab(m.label_human, m.label_llm).reindex(index=LABELS, columns=LABELS, fill_value=0)
        lines += ["| human \\ judge | " + " | ".join(LABELS) + " |", "|" + "---|" * (len(LABELS) + 1)]
        lines += [f"| {i} | " + " | ".join(str(x) for x in r) + " |" for i, r in ct.iterrows()]
        lines += ["", "Per system, human vs judge:", ""]
        for s, g in m.groupby("system"):
            lines.append(f"- {s}: hallucination human {(g.label_human == 'hallucination').mean():.0%} / judge "
                         f"{(g.label_llm == 'hallucination').mean():.0%}; correct+partial human "
                         f"{g.label_human.isin(['correct', 'partially correct']).mean():.0%} / judge "
                         f"{g.label_llm.isin(['correct', 'partially correct']).mean():.0%}")
        lines.append("")

    # --- test set
    t = flatten("test|")
    if len(t):
        t["system"] = pd.Categorical(t.system, TEST_MODELS, ordered=True)
        t = t.sort_values(["system", "lang"])
        full = t[t.system.isin(["base", "medbot_old", "medbot_full", "medbot_full_len768"])]
        lines += ["## 2. Test set, 450 questions (150 per language)", ""] + pct_table(full, ["system"]) + [""]
        lines += ["By language:", ""] + pct_table(full, ["system", "lang"]) + [""]
        sub_rows = set(t[t.system == "lingsante"].set_index(["lang", "row"]).index)
        sub = t[[ (l, r) in sub_rows for l, r in zip(t.lang, t.row)]]
        lines += ["## 3. All six systems on the 150-question subset (50 per language) that Saluki / LingSante answered", ""]
        lines += pct_table(sub, ["system"]) + [""]

        piv = t.pivot_table(index=["lang", "row"], columns="system", values="score", observed=False)
        lines += ["## 4. Paired difference in judge score (1-5), 95 % bootstrap CI", "",
                  "| comparison | n | Δ score | 95 % CI |", "|---|---|---|---|"]
        for a_, b_ in [("medbot_old", "base"), ("medbot_full", "base"), ("medbot_full_len768", "base"),
                       ("medbot_full_len768", "medbot_full"), ("medbot_full", "lingsante"), ("medbot_full", "saluki"),
                       ("lingsante", "base")]:
            p = piv[[a_, b_]].dropna()
            mu, lo, hi = bootstrap_diff(p[a_].to_numpy(), p[b_].to_numpy())
            lines.append(f"| {DISPLAY.get(a_, a_)} − {DISPLAY.get(b_, b_)} | {len(p)} | {mu:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
        lines.append("")

        # --- judge vs automatic metrics
        d = pd.read_json(ROOT / "results/harness/per_question_answers.jsonl", lines=True)
        d = d[(d.split == "test") & (d.variant == "medquad")].rename(columns={"model": "system"})
        mm = t.astype({"system": str}).merge(d[["system", "lang", "row", "chrf_s", "semantic"]], on=["system", "lang", "row"])
        lines += ["## 5. Do chrF / semantic similarity track the judge?", "",
                  "| judge label | n | mean chrF | mean semantic |", "|---|---|---|---|"]
        for l in LABELS:
            g = mm[mm.label == l]
            if len(g):
                lines.append(f"| {l} | {len(g)} | {g.chrf_s.mean():.1f} | {g.semantic.mean():.3f} |")
        rho = mm[["score", "chrf_s", "semantic"]].corr(method="spearman")
        lines += ["", f"Spearman ρ (judge score vs chrF) = {rho.loc['score', 'chrf_s']:.2f}, "
                      f"vs semantic = {rho.loc['score', 'semantic']:.2f}.", ""]

        ex = mm[(mm.label == "hallucination") & mm.system.isin(["medbot_full", "medbot_full_len768"])]
        ex = ex.sort_values("chrf_s", ascending=False).head(8)
        lines += ["## 6. medbot_new hallucinations with HIGH chrF (examples the metrics miss)", ""]
        lines += [f"- [{r.lang} row {r.row}, chrF {r.chrf_s:.0f}] {r.reason}" for r in ex.itertuples()]
        lines.append("")
        t.to_csv(OUT / f"judge_test_{MODEL}.csv", index=False)

    (OUT / f"LLM_JUDGE_{MODEL}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


JUDGES = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemma-4-31b-it"]  # first = primary (best κ vs human)


def combine() -> None:
    """Cross-judge summary -> results/llm_judge/judges_combined.md: agreement with the manual labels and between
    judges, and the majority-vote label per answer (≥ 2 of 3 judges; ties -> primary judge)."""
    from sklearn.metrics import cohen_kappa_score

    global MODEL, CACHE
    frames, val = {}, {}
    for j in JUDGES:
        MODEL, CACHE = j, OUT / f"cache_{j}.jsonl"
        frames[j] = flatten("test|").set_index(["lang", "row", "system"])
        val[j] = flatten("val|")
    a = pd.read_csv(ROOT / "results/annotation/annotated_sample.csv")
    lines = ["| judge | test answers judged | exact agreement with human (60) | κ | good-vs-bad agreement | hallucination recall / precision |",
             "|---|---|---|---|---|---|"]
    bad = {"hallucination", "degenerate", "off-topic / evasive"}
    for j in JUDGES:
        m = a.merge(val[j], on=["lang", "row", "system"], suffixes=("_h", "_j"))
        hh, jh = m.label_h == "hallucination", m.label_j == "hallucination"
        lines.append(f"| {j} | {len(frames[j])} | {(m.label_h == m.label_j).mean():.0%} | "
                     f"{cohen_kappa_score(m.label_h, m.label_j):.2f} | {(m.label_h.isin(bad) == m.label_j.isin(bad)).mean():.0%} | "
                     f"{(hh & jh).sum() / hh.sum():.0%} / {(hh & jh).sum() / max(jh.sum(), 1):.0%} |")
    lines += ["", "Agreement between judges on the test answers (same answers, Cohen's κ on the 5 labels):", "",
              "| pair | n | exact | κ |", "|---|---|---|---|"]
    for i, x in enumerate(JUDGES):
        for y in JUDGES[i + 1:]:
            jn = frames[x][["label"]].join(frames[y][["label"]], rsuffix="_y", how="inner")
            lines.append(f"| {x} vs {y} | {len(jn)} | {(jn.label == jn.label_y).mean():.0%} | "
                         f"{cohen_kappa_score(jn.label, jn.label_y):.2f} |")

    # majority vote
    allj = pd.concat({j: f[["label", "score"]] for j, f in frames.items()}, axis=1)
    def vote(r):
        labs = [r[(j, "label")] for j in JUDGES if isinstance(r[(j, "label")], str)]
        best = pd.Series(labs).value_counts()
        return best.index[0] if best.iloc[0] >= 2 else r[(JUDGES[0], "label")]
    mv = pd.DataFrame({"label": allj.apply(vote, axis=1),
                       "score": allj.xs("score", axis=1, level=1).mean(axis=1)}).reset_index()
    mv.to_csv(OUT / "judge_majority_vote.csv", index=False)
    mv["system"] = pd.Categorical(mv.system, TEST_MODELS, ordered=True)
    lines += ["", "## Majority vote of the three judges", "", "All 450 test questions:", ""]
    lines += pct_table(mv[mv.system.isin(TEST_MODELS[:4])].sort_values("system").assign(lang_ok=True), ["system"])[:-0 or None]
    sub = set(mv[mv.system == "lingsante"].set_index(["lang", "row"]).index)
    s = mv[[(l, r) in sub for l, r in zip(mv.lang, mv.row)]].sort_values("system").assign(lang_ok=True)
    lines += ["", "Subset answered by all six systems (150 questions, 50 per language):", ""] + pct_table(s, ["system"])
    lines += ["", "By language on that subset (score 1-5, mean of judges):", "",
              "| system | EN | RU | KK |", "|---|---|---|---|"]
    for sys_, g in s.groupby("system", observed=True):
        sc = g.groupby("lang").score.mean()
        lines.append(f"| {DISPLAY.get(sys_, sys_)} | {sc.get('en', np.nan):.2f} | {sc.get('ru', np.nan):.2f} | {sc.get('kk', np.nan):.2f} |")
    text = "\n".join(l for l in lines if "lang ok" not in l or True)
    (OUT / "judges_combined.md").write_text(text + "\n", encoding="utf-8")
    print(text)



PLUS_MODELS = ["medbot_old", "medbot_plus_A", "medbot_plus_B"]


def plus() -> None:
    """medbot_old vs its continued versions A (one more epoch) and B (+ paraphrases), same blind protocol."""
    d = pd.read_json(ROOT / "results/harness/per_question_answers.jsonl", lines=True)
    d = d[(d.split == "test") & (d.variant == "medquad") & d.model.isin(PLUS_MODELS)]
    groups = []
    for (lang, row), g in d.groupby(["lang", "row"]):
        groups.append({"key": f"plus|{lang}|{row}", "lang": lang, "q": g.q.iloc[0], "ref": g.ref.iloc[0],
                       "answers": dict(zip(g.model, g.answer.fillna("")))})
    judge_groups(groups)


def plus_report() -> None:
    """results/llm_judge/plus_AB.md: per judge and majority vote, old vs A vs B, paired bootstrap of the score."""
    global MODEL, CACHE
    judges = [j for j in os.environ.get("PLUS_JUDGES", "gemma-4-31b-it,gemini-3.1-flash-lite").split(",")]
    lines = ["# LLM judges: medbot_old vs medbot_plus_A vs medbot_plus_B (450 test questions)", "",
             "Blind: the three answers of one question in one prompt under random letters. Judges: "
             + ", ".join(judges) + ". Script: `scripts/llm_judge.py plus`.", ""]
    frames = []
    for j in judges:
        MODEL, CACHE = j, OUT / f"cache_{j}.jsonl"
        f = flatten("plus|")
        if not len(f):
            continue
        f["judge"] = j
        frames.append(f)
        f["system"] = pd.Categorical(f.system, PLUS_MODELS, ordered=True)
        lines += [f"## Judge {j} ({f[['lang', 'row']].drop_duplicates().shape[0]} questions)", ""]
        lines += pct_table(f.sort_values("system"), ["system"]) + [""]
        lines += pct_table(f.sort_values(["lang", "system"]), ["lang", "system"]) + [""]
        p = f.pivot_table(index=["lang", "row"], columns="system", values="score", observed=True).dropna()
        for m in PLUS_MODELS[1:]:
            mean, lo, hi = bootstrap_diff(p[m].values, p["medbot_old"].values)
            lines.append(f"- score {m} − medbot_old: **{mean:+.2f}** [{lo:+.2f}, {hi:+.2f}] (n = {len(p)})")
        lines.append("")
    text = "\n".join(lines) + "\n"
    (OUT / "plus_AB.md").write_text(text, encoding="utf-8")
    print(text)


# RAFT vs its starting point medbot_plus_A, both with the same RAG v2 context (own answer hidden),
# plus medbot_plus_A without RAG as a reference. Answers come straight from the lm-eval samples files.
RAFT_SYSTEMS = {"medbot_plus_A": ("medbot_plus_A", "medquad_heldout_"),
                "medbot_plus_A+rag2": ("medbot_plus_A_rag2same", "medquad_heldout_rag2hidden_"),
                "medbot_raft+rag2": ("medbot_raft_rag2same", "medquad_heldout_rag2hidden_")}


def _samples(folder: str, task_prefix: str) -> dict[tuple[str, int], dict]:
    import importlib.util

    spec = importlib.util.spec_from_file_location("medquad_utils", ROOT / "harness/tasks/medquad/utils.py")
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    out = {}
    for lang in ("en", "ru", "kk"):
        files = sorted((ROOT / "results/harness" / folder).glob(f"*/samples_{task_prefix}{lang}_*.jsonl"))
        if not files:
            raise SystemExit(f"no samples for {folder} {task_prefix}{lang}")
        for line in files[-1].open(encoding="utf-8"):  # latest run
            s = json.loads(line)
            row = s["doc"].get("row", s["doc_id"])
            out[(lang, row)] = {"q": s["doc"]["q"], "ref": s["doc"]["ref"],
                                "answer": utils.clean(s["resps"][0][0], s["doc"]["lang"])}
    return out


def raft() -> None:
    data = {name: _samples(*src) for name, src in RAFT_SYSTEMS.items()}
    keys = set.intersection(*(set(d) for d in data.values()))
    groups = []
    for lang, row in sorted(keys):
        first = data["medbot_plus_A"][(lang, row)]
        groups.append({"key": f"raft|{lang}|{row}", "lang": lang, "q": first["q"], "ref": first["ref"],
                       "answers": {name: data[name][(lang, row)]["answer"] for name in RAFT_SYSTEMS}})
    judge_groups(groups)


def raft_report() -> None:
    """results/llm_judge/raft.md: A without RAG, A + RAG v2, RAFT + RAG v2; paired bootstrap vs A + RAG v2."""
    global MODEL, CACHE
    systems, base = list(RAFT_SYSTEMS), "medbot_plus_A+rag2"
    judges = os.environ.get("PLUS_JUDGES", "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemma-4-31b-it").split(",")
    lines = ["# LLM judges: RAFT vs medbot_plus_A, same RAG v2 context (450 test questions)", "",
             "RAG v2: same-language hybrid search (BM25 + bge-m3), the question's own answer removed from the context. "
             "Blind: the three answers of one question in one prompt under random letters. Judges: "
             + ", ".join(judges) + ". Script: `scripts/llm_judge.py raft`.", ""]
    for j in judges:
        MODEL, CACHE = j, OUT / f"cache_{j}.jsonl"
        f = flatten("raft|")
        if not len(f):
            continue
        f["system"] = pd.Categorical(f.system, systems, ordered=True)
        lines += [f"## Judge {j} ({f[['lang', 'row']].drop_duplicates().shape[0]} questions)", ""]
        lines += pct_table(f.sort_values("system"), ["system"]) + [""]
        lines += pct_table(f.sort_values(["lang", "system"]), ["lang", "system"]) + [""]
        p = f.pivot_table(index=["lang", "row"], columns="system", values="score", observed=True).dropna()
        for m in systems:
            if m != base:
                mean, lo, hi = bootstrap_diff(p[m].values, p[base].values)
                lines.append(f"- score {m} − {base}: **{mean:+.2f}** [{lo:+.2f}, {hi:+.2f}] (n = {len(p)})")
        lines.append("")
    text = "\n".join(lines) + "\n"
    (OUT / "raft.md").write_text(text, encoding="utf-8")
    print(text)


# DPO v2 vs its starting point RAFT, both with the same RAG v2 context (own answer hidden), plus medbot_plus_A
# without RAG (best model without context) as the reference for the final choice.
DPO_SYSTEMS = {"medbot_plus_A": ("medbot_plus_A", "medquad_heldout_"),
               "medbot_raft+rag2": ("medbot_raft_rag2same", "medquad_heldout_rag2hidden_"),
               "medbot_dpo2+rag2": ("medbot_dpo2_rag2same", "medquad_heldout_rag2hidden_")}
DPO_PAIRS = [("medbot_dpo2+rag2", "medbot_raft+rag2"), ("medbot_dpo2+rag2", "medbot_plus_A")]


def dpo() -> None:
    data = {name: _samples(*src) for name, src in DPO_SYSTEMS.items()}
    keys = set.intersection(*(set(d) for d in data.values()))
    groups = []
    for lang, row in sorted(keys):
        first = data["medbot_plus_A"][(lang, row)]
        groups.append({"key": f"dpo|{lang}|{row}", "lang": lang, "q": first["q"], "ref": first["ref"],
                       "answers": {name: data[name][(lang, row)]["answer"] for name in DPO_SYSTEMS}})
    judge_groups(groups)


def dpo_live() -> None:
    """Judge DPO v2 + RAG answers while the eval is still running: read them from the lm-eval cache
    (results/lm_cache/dpo2_rag2same_rank0.db), matching prompts by the cache hash of the RAFT + RAG v2 requests
    (same questions, same retrieved context). Repeats every 5 min until all 450 are judged; same keys as `dpo`."""
    import hashlib
    import pickle
    import sqlite3

    import importlib.util

    spec = importlib.util.spec_from_file_location("medquad_utils", ROOT / "harness/tasks/medquad/utils.py")
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    base = {n: _samples(*DPO_SYSTEMS[n]) for n in ("medbot_plus_A", "medbot_raft+rag2")}
    by_hash = {}
    for lang in ("en", "ru", "kk"):
        f = sorted((ROOT / "results/harness/medbot_raft_rag2same").glob(f"*/samples_medquad_heldout_rag2hidden_{lang}_*.jsonl"))[-1]
        for line in f.open(encoding="utf-8"):
            s = json.loads(line)
            a = s["arguments"]["gen_args_0"]
            h = hashlib.sha256(json.dumps(["generate_until", a["arg_0"], a["arg_1"]]).encode("utf-8")).hexdigest()
            by_hash[h] = (lang, s["doc"].get("row", s["doc_id"]))
    db = ROOT / "results/lm_cache/dpo2_rag2same_rank0.db"
    while True:
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        cached = {by_hash[k]: pickle.loads(v) for k, v in con.execute("select key, value from unnamed") if k in by_hash}
        con.close()
        groups = []
        for (lang, row), text in sorted(cached.items()):
            first = base["medbot_plus_A"][(lang, row)]
            answers = {n: base[n][(lang, row)]["answer"] for n in base}
            answers["medbot_dpo2+rag2"] = utils.clean(text, lang)
            groups.append({"key": f"dpo|{lang}|{row}", "lang": lang, "q": first["q"], "ref": first["ref"],
                           "answers": answers})
        judge_groups(groups, workers=4)
        if len(load_cache().keys() & {g["key"] for g in groups}) >= len(by_hash):
            print("all judged", flush=True)
            return
        time.sleep(300)


def dpo_report() -> None:
    """results/llm_judge/dpo.md: A without RAG, RAFT + RAG v2, DPO v2 + RAG v2; paired bootstrap of DPO."""
    global MODEL, CACHE
    systems = list(DPO_SYSTEMS)
    judges = os.environ.get("PLUS_JUDGES", "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemma-4-31b-it").split(",")
    lines = ["# LLM judges: DPO v2 vs RAFT (both with RAG v2) and medbot_plus_A without RAG (450 test questions)", "",
             "DPO v2 = RAFT further trained with DPO against answers with invented numbers (scripts/dpo.py). "
             "RAG v2: same-language search, the question's own answer removed. Blind: the three answers of one "
             "question in one prompt under random letters. Judges: " + ", ".join(judges)
             + ". Script: `scripts/llm_judge.py dpo`.", ""]
    for j in judges:
        MODEL, CACHE = j, OUT / f"cache_{j}.jsonl"
        f = flatten("dpo|")
        if not len(f):
            continue
        f["system"] = pd.Categorical(f.system, systems, ordered=True)
        lines += [f"## Judge {j} ({f[['lang', 'row']].drop_duplicates().shape[0]} questions)", ""]
        lines += pct_table(f.sort_values("system"), ["system"]) + [""]
        lines += pct_table(f.sort_values(["lang", "system"]), ["lang", "system"]) + [""]
        p = f.pivot_table(index=["lang", "row"], columns="system", values="score", observed=True).dropna()
        for m, base in DPO_PAIRS:
            mean, lo, hi = bootstrap_diff(p[m].values, p[base].values)
            lines.append(f"- score {m} − {base}: **{mean:+.2f}** [{lo:+.2f}, {hi:+.2f}] (n = {len(p)})")
        for m, base in DPO_PAIRS:
            h = f.assign(h=(f.label == "hallucination").astype(float)).pivot_table(
                index=["lang", "row"], columns="system", values="h", observed=True).dropna()
            mean, lo, hi = bootstrap_diff(h[m].values, h[base].values)
            lines.append(f"- hallucination share {m} − {base}: **{mean:+.1%}** [{lo:+.1%}, {hi:+.1%}]")
        lines.append("")
    text = "\n".join(lines) + "\n"
    (OUT / "dpo.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    {"validate": validate, "test": test, "report": report, "combine": combine, "plus": plus,
     "plus_report": plus_report, "raft": raft, "raft_report": raft_report,
     "dpo": dpo, "dpo_live": dpo_live, "dpo_report": dpo_report}[sys.argv[1]]()
