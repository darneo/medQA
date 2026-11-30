"""RAG v2: поиск по кускам полных ответов, гибрид BM25 + векторы, межъязыковой поиск, reranker и порог.

Чем отличается от medqa/rag.py (старый индекс не меняется — старые цифры воспроизводимы):

1. **Куски.** Ответ режется на куски ~CHUNK_CHARS символов по границам абзацев / предложений; в индекс идёт
   «вопрос + кусок». Раньше — вопрос + первые 600 символов ответа, середина и конец длинных ответов не искались.
2. **Гибрид.** Векторный поиск bge-m3 + BM25 (точное совпадение слов: редкие болезни, гены). Списки
   объединяются через Reciprocal Rank Fusion (RRF). BM25 — только когда язык вопроса = язык базы.
3. **Межъязыковой поиск.** search_langs=("en",) — казахский / русский вопрос ищется в английских
   оригиналах NIH (без ошибок машинного перевода, см. scripts/kk_term_audit.py); bge-m3 многоязычная.
4. **Reranker + порог.** Кандидатов пересортировывает cross-encoder bge-reranker-v2-m3; если лучший
   балл ниже порога — справки нет вовсе (модель отвечает без RAG, а не по чужим соседям).
5. **Свой ответ прячется по номеру строки во всех языках** (hide_rows): иначе при межъязыковом поиске
   казахский вопрос нашёл бы собственный английский ответ — утечка.

    python -m medqa.rag2 build [--rows N] [--out DIR]     # индекс (видеокарта ускоряет в ~20 раз)
    python -m medqa.rag2 search "Белдеулік теміреткі деген не?" --lang kk --search-langs en
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, LANGS, RAG_EMBED_MODEL
from .data import col, load_dataset

RAG2_INDEX_DIR = DATA_DIR / "rag2_index"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
CHUNK_CHARS = 700
RRF_K = 60
CANDIDATES = 30   # сколько кандидатов из каждого поиска идёт в слияние / reranker


# ---------------------------------------------------------------- куски

def chunk_text(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Куски до ~size символов: сначала по абзацам, длинные абзацы — по предложениям."""
    units = []
    for para in re.split(r"\n\s*\n|\n", str(text).strip()):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            units.append(para)
        else:
            units.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip())
    chunks, cur = [], ""
    for u in units:
        if cur and len(cur) + 1 + len(u) > size:
            chunks.append(cur)
            cur = u
        else:
            cur = f"{cur}\n{u}" if cur else u
    if cur:
        chunks.append(cur)
    return chunks or [str(text)[:size]]


# ---------------------------------------------------------------- BM25 (sklearn, без лишних пакетов)

class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        from sklearn.feature_extraction.text import CountVectorizer

        self.vec = CountVectorizer(token_pattern=r"(?u)\b\w\w+\b", lowercase=True)
        tf = self.vec.fit_transform(texts).tocsc().astype(np.float32)
        n = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean())
        w = tf.data * (k1 + 1) / denom * self.idf[tf.col]
        from scipy.sparse import csr_matrix

        self.w = csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).T.tocsr()  # term × doc

    def scores(self, query: str) -> np.ndarray:
        q = self.vec.transform([query])
        return (q.astype(bool).astype(np.float32) @ self.w).toarray().ravel()


# ---------------------------------------------------------------- индекс

def _encoder(model_name: str, device: str | None):
    from .rag import _encoder as enc

    return enc(model_name, device)


class RAG2Index:
    def __init__(self, index_dir: Path | str = RAG2_INDEX_DIR, device: str = "cpu", reranker: bool = False):
        self.index_dir = Path(index_dir)
        if not (self.index_dir / "meta.json").exists():
            raise FileNotFoundError(f"Нет индекса RAG v2 в {self.index_dir} — соберите: python -m medqa.rag2 build")
        self.meta = json.loads((self.index_dir / "meta.json").read_text(encoding="utf-8"))
        self.passages = pd.read_parquet(self.index_dir / "passages.parquet")
        self.emb = np.load(self.index_dir / "embeddings.npy").astype(np.float32)
        self.device = device
        self.use_reranker = reranker
        self._model = self._reranker = None
        langs = self.passages["lang"].to_numpy()
        self._by_lang = {lang: np.flatnonzero(langs == lang) for lang in LANGS}
        self._rows = self.passages["row"].to_numpy()
        self._bm25 = {}

    @property
    def model(self):
        if self._model is None:
            self._model = _encoder(self.meta["model"], self.device)
        return self._model

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(RERANK_MODEL, device=self.device, max_length=512)
        return self._reranker

    def bm25(self, lang: str) -> BM25:
        if lang not in self._bm25:
            idx = self._by_lang[lang]
            p = self.passages.iloc[idx]
            self._bm25[lang] = BM25((p["question"] + " " + p["chunk"]).tolist())
        return self._bm25[lang]

    @staticmethod
    def build(df: pd.DataFrame | None = None, index_dir: Path | str = RAG2_INDEX_DIR, rows: int | None = None,
              model_name: str = RAG_EMBED_MODEL, device: str | None = None, batch_size: int = 32) -> Path:
        data = df if df is not None else load_dataset()
        if rows:
            data = data.iloc[:rows]
        recs = []
        for i, r in data.iterrows():
            for lang in LANGS:
                for c, chunk in enumerate(chunk_text(r[col("answer", lang)])):
                    recs.append({"row": int(i), "lang": lang, "chunk_id": c, "question": str(r[col("question", lang)]),
                                 "chunk": chunk})
        passages = pd.DataFrame(recs)
        t0 = time.time()
        model = _encoder(model_name, device)
        print(f"RAG v2: {len(passages)} кусков из {len(data)} строк × {len(LANGS)} языка, {model_name}, {model.device}",
              flush=True)
        emb = model.encode((passages["question"] + "\n" + passages["chunk"]).tolist(), batch_size=batch_size,
                           normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        passages.to_parquet(index_dir / "passages.parquet", index=False)
        np.save(index_dir / "embeddings.npy", emb.astype(np.float16))
        meta = {"model": model_name, "chunks": len(passages), "rows": len(data), "chunk_chars": CHUNK_CHARS,
                "dim": int(emb.shape[1]), "built_seconds": round(time.time() - t0)}
        (index_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Индекс сохранён в {index_dir} за {meta['built_seconds']} с", flush=True)
        return index_dir

    # ------------------------------------------------------------ поиск

    def search_many(self, queries: list[tuple[str, str]], k: int = 3, search_langs: tuple[str, ...] | None = None,
                    hybrid: bool = True, threshold: float | None = None,
                    hide_rows: list[int | None] | None = None) -> list[list[dict]]:
        """Для каждого (вопрос, язык) — до k кусков: [{score, question, answer, row, lang}].

        search_langs — в каких языках искать (по умолчанию язык вопроса); hide_rows[i] — строка, которую
        нельзя возвращать для i-го вопроса (свой ответ, во всех языках). threshold: балл reranker (0..1),
        без reranker — косинус bge-m3; если лучший кандидат ниже порога, результат пустой.
        """
        vecs = self.model.encode([q for q, _ in queries], normalize_embeddings=True, convert_to_numpy=True,
                                 batch_size=32).astype(np.float32)
        out = []
        for n, (vec, (q, lang)) in enumerate(zip(vecs, queries)):
            hide = hide_rows[n] if hide_rows else None
            langs = search_langs or (lang,)
            idx = np.concatenate([self._by_lang[l] for l in langs])
            dense = self.emb[idx] @ vec
            if hide is not None:
                dense = np.where(self._rows[idx] == hide, -np.inf, dense)
            ranks = {}
            for r, t in enumerate(np.argsort(-dense)[:CANDIDATES]):
                ranks[idx[t]] = ranks.get(idx[t], 0) + 1 / (RRF_K + r)
            if hybrid and lang in langs:
                lidx = self._by_lang[lang]
                bm = self.bm25(lang).scores(q)
                if hide is not None:
                    bm = np.where(self._rows[lidx] == hide, -np.inf, bm)
                for r, t in enumerate(np.argsort(-bm)[:CANDIDATES]):
                    if np.isfinite(bm[t]) and bm[t] > 0:
                        ranks[lidx[t]] = ranks.get(lidx[t], 0) + 1 / (RRF_K + r)
            cand = sorted(ranks, key=lambda p: -ranks[p])[:CANDIDATES]
            cos = {p: float(self.emb[p] @ vec) for p in cand}
            if self.use_reranker:
                pairs = [(q, f"{self.passages.at[p, 'question']}\n{self.passages.at[p, 'chunk']}") for p in cand]
                rs = self.reranker.predict(pairs, activation_fn=_sigmoid, show_progress_bar=False)
                scored = sorted(zip(cand, map(float, rs)), key=lambda x: -x[1])
            else:
                scored = [(p, cos[p]) for p in cand]
            hits, seen = [], set()
            for p, s in scored:
                if threshold is not None and s < threshold:
                    break
                key = (int(self._rows[p]), self.passages.at[p, "lang"])
                if key in seen:  # один кусок на строку: разнообразие справки
                    continue
                seen.add(key)
                rec = self.passages.iloc[p]
                hits.append({"score": s, "cos": cos[p], "question": rec["question"], "answer": rec["chunk"],
                             "row": int(rec["row"]), "lang": rec["lang"]})
                if len(hits) == k:
                    break
            out.append(hits)
        return out

    def search(self, question: str, lang: str, k: int = 3, **kw) -> list[dict]:
        return self.search_many([(question, lang)], k, **kw)[0]


def _sigmoid(x):
    import torch

    return torch.sigmoid(x)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rows", type=int, default=None, help="только первые N строк (проверка)")
    b.add_argument("--out", default=str(RAG2_INDEX_DIR))
    b.add_argument("--device", default=None)
    s = sub.add_parser("search")
    s.add_argument("question")
    s.add_argument("--lang", default="en", choices=LANGS)
    s.add_argument("--search-langs", default=None, help="например en или en,ru")
    s.add_argument("--k", type=int, default=3)
    s.add_argument("--index", default=str(RAG2_INDEX_DIR))
    s.add_argument("--rerank", action="store_true")
    s.add_argument("--threshold", type=float, default=None)
    s.add_argument("--no-hybrid", action="store_true")
    a = p.parse_args()
    if a.cmd == "build":
        RAG2Index.build(index_dir=a.out, rows=a.rows, device=a.device)
        return
    idx = RAG2Index(a.index, reranker=a.rerank)
    langs = tuple(a.search_langs.split(",")) if a.search_langs else None
    for h in idx.search(a.question, a.lang, a.k, search_langs=langs, hybrid=not a.no_hybrid, threshold=a.threshold):
        print(f"[{h['score']:.3f} cos {h['cos']:.3f}] ({h['lang']}, row {h['row']}) {h['question']}\n   "
              f"{h['answer'][:200]}")


if __name__ == "__main__":
    main()
