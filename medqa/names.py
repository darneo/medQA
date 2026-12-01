"""Post-filter for distorted rare names: if the answer misspells a rare term from the question (disease, gene,
syndrome), the misspelled word is replaced with the question's spelling, keeping the answer's own ending.

    fix_names("Акаталасемияны емдеу...", "...актадиоземияның белгілері...", "kk")
    → ("...акаталасемияның белгілері...", [("актадиоземияның", "акаталасемияның")])

Why: medbot keeps the structure of NIH answers but often garbles rare names (акаталасемия → актадиоземия), even
when the question spells them correctly. No retraining needed.

Rules (conservative, to avoid "fixing" correct words):
  - only rare question words (≥ 6 letters, in fewer than RARE_DF rows of the dataset for that language);
  - the answer word must be close to the term (similarity ≥ MIN_RATIO) but not just an inflected form of it
    (same stem up to the last 3 letters → left as is);
  - the answer word must not be a frequent dataset word itself, nor start with the stem of one (a different real
    term or a rare inflection of a common word is not a typo);
  - the answer's case ending is kept: base of the question term + the answer word's tail after the aligned part.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache

WORD_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)
MIN_LEN = 6
RARE_DF = 40        # a term is "rare" if it appears in fewer rows of the dataset (per language)
REAL_WORD_DF = 3    # an answer word seen in at least this many rows is treated as a real word, not a typo
MIN_RATIO = 0.72
STEM_SLACK = {"en": 3, "ru": 4, "kk": 5}  # inflection: same word up to the last N letters (Kazakh suffix chains)


@lru_cache(maxsize=3)
def doc_freq(lang: str) -> dict[str, int]:
    """Row frequency of each lower-case word in the dataset's questions + answers for this language."""
    from .data import col, load_dataset

    df = load_dataset()
    freq: dict[str, int] = {}
    for q, a in zip(df[col("question", lang)], df[col("answer", lang)]):
        for w in set(WORD_RE.findall(f"{q} {a}".lower())):
            freq[w] = freq.get(w, 0) + 1
    return freq


@lru_cache(maxsize=3)
def frequent_stems(lang: str) -> frozenset[str]:
    """Prefixes (5+ letters) of words seen in at least REAL_WORD_DF rows: an answer word whose stem is one of them is
    a real word with an unusual ending (суықтар, жөтелдер, кешендерінде), not a garbled name."""
    out = set()
    for w, n in doc_freq(lang).items():
        if n >= REAL_WORD_DF:
            out.update(w[:k] for k in range(5, len(w) + 1))
    return frozenset(out)


def _inflected(w: str, t: str, slack: int) -> bool:
    """w is t with another ending (or a part of a hyphenated w is), e.g. лимфоциты / лимфоцитарный."""
    for part in [w, *w.split("-")]:
        n = min(len(part), len(t)) - slack
        if n >= 4 and part[:n] == t[:n]:
            return True
    return False


def _repair(w: str, t: str, slack: int) -> str | None:
    """Question spelling with the answer's ending, or None if the ending cannot be aligned safely."""
    blocks = [b for b in SequenceMatcher(None, w, t, autojunk=False).get_matching_blocks() if b.size]
    if not blocks:
        return None
    last = blocks[-1]
    t_end, w_end = last.b + last.size, last.a + last.size
    if t_end < len(t) - slack:  # the end of the term is not matched: not the same word
        return None
    return t[:t_end] + w[w_end:]


def fix_names(question: str, answer: str, lang: str, freq: dict[str, int] | None = None,
              stems: frozenset[str] | None = None) -> tuple[str, list[tuple[str, str]]]:
    """(fixed answer, [(old word, new word), ...]). freq / stems default to the dataset's (doc_freq, frequent_stems)."""
    if freq is None:
        freq, stems = doc_freq(lang), frequent_stems(lang)
    slack = STEM_SLACK.get(lang, 3)
    terms = {w.lower(): w for w in WORD_RE.findall(question)
             if len(w) >= MIN_LEN and freq.get(w.lower(), 0) < RARE_DF}  # lower → spelling in the question
    if not terms:
        return answer, []
    changes: list[tuple[str, str]] = []

    def sub(m: re.Match) -> str:
        word = m.group(0)
        w = word.lower()
        if len(w) < MIN_LEN or w in terms or freq.get(w, 0) >= REAL_WORD_DF:
            return word
        if stems is not None and w[:max(5, len(w) - slack)] in stems:
            return word
        best, score = None, 0.0
        for t in terms:
            if _inflected(w, t, slack):
                return word
            r = SequenceMatcher(None, w, t, autojunk=False).ratio()
            if r > score:
                best, score = t, r
        if best is None or score < MIN_RATIO:
            return word
        new = _repair(w, terms[best].lower(), slack)
        if not new or new == w:
            return word
        orig = terms[best]  # keep the question's capitalisation inside the term (Лангера-Гедиона)
        new = "".join(o if o.lower() == c else c for o, c in zip(orig, new)) + new[len(orig):]
        new = new[0].upper() + new[1:] if word[0].isupper() else new[0].lower() + new[1:]
        changes.append((word, new))
        return new

    return WORD_RE.sub(sub, answer), changes
