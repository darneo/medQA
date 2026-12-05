"""Figures for the "improving the model" slides (30.11-05.12) -> slides/figures/improve_*.pdf / .png.

    .venv\\Scripts\\python.exe scripts\\make_improvement_figures.py

All numbers are read from result files: models/*/train_report.json, results/train_dpo2.log,
results/harness/<run>/*/results_*.json, the LLM-judge caches (prefix "dpo|") and the invented-number rule of
scripts/invented_numbers.py.
"""

from __future__ import annotations

import ast
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "slides" / "figures"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

RUNS = [  # (label, harness folder, colour)
    ("medbot_old", "medbot_old", "#9aa5b1"),
    ("plus_A", "medbot_plus_A", "#5b8fd6"),
    ("plus_B", "medbot_plus_B", "#a9c4ec"),
    ("plus_A + RAG", "medbot_plus_A_rag2same", "#e3a33b"),
    ("RAFT + RAG", "medbot_raft_rag2same", "#1f4e9c"),
    ("DPO + RAG", "medbot_dpo2_rag2same", "#2e7d32"),
]
LANGS = ["en", "ru", "kk"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)


def harness_results(folder: str) -> dict[str, dict]:
    files = sorted(glob.glob(str(ROOT / "results/harness" / folder / "*" / "results_*.json")))
    out = {}
    for f in files:  # later files overwrite earlier ones; keep only the held-out MedQuAD tasks
        for task, v in json.load(open(f, encoding="utf-8"))["results"].items():
            m = re.match(r"medquad_heldout(?:_rag2hidden)?_(en|ru|kk)$", task)
            if m:
                out[m.group(1)] = {k.split(",")[0]: x for k, x in v.items() if isinstance(x, float)}
    return out


def fig_val_curves():
    """improve_val_ab: validation loss of stages A, B and RAFT; improve_dpo_val: DPO v2 validation pairs."""
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name, label, c, offset in [("medbot_plus_A", "stage A (1 more epoch)", "#5b8fd6", 0),
                                   ("medbot_plus_B", "stage B (paraphrases, after A)", "#e3a33b", 4850)]:
        r = json.load(open(ROOT / f"models/{name}/train_report.json", encoding="utf-8"))
        ax.plot([offset + p["step"] for p in r["val_curve"]], [p["eval_loss"] for p in r["val_curve"]], "o-",
                color=c, label=label, ms=4)
    ax.set(title="Validation loss, 600 held-out examples", xlabel="step", ylabel="cross-entropy")
    ax.legend(fontsize=9)
    save(fig, "improve_val_ab")

    t = (ROOT / "results/train_dpo2.log").read_text(encoding="utf-8", errors="ignore")
    ev = [ast.literal_eval(m.group(0)) for m in re.finditer(r"\{'eval_loss'[^}]*\}", t)]
    ep = [float(e.get("epoch", 0)) for e in ev]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.plot(ep, [float(e["eval_rewards/accuracies"]) for e in ev], "o-", color="#2e7d32", ms=4, label="pair accuracy")
    ax2 = ax.twinx()
    ax2.plot(ep, [float(e["eval_rewards/margins"]) for e in ev], "s--", color="#c0504d", ms=4, label="reward margin")
    ax2.spines["top"].set_visible(False)
    ax.set(title="DPO v2: 48 validation pairs", xlabel="epoch", ylabel="accuracy", ylim=(0.4, 1.02))
    ax2.set_ylabel("margin")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="center right")
    save(fig, "improve_dpo_val")


def fig_chrf():
    fig, ax = plt.subplots(figsize=(10, 3.9))
    w = 0.13
    for i, (label, folder, c) in enumerate(RUNS):
        r = harness_results(folder)
        vals = [r[l]["chrf"] for l in LANGS]
        x = np.arange(3) + (i - (len(RUNS) - 1) / 2) * w
        ax.bar(x, vals, w, color=c, label=label)
        for xx, v in zip(x, vals):
            ax.text(xx, v + 0.4, f"{v:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(3), ["English", "Russian", "Kazakh"])
    ax.set(ylabel="chrF (test, 150 q / lang)", ylim=(20, 53))
    ax.legend(ncol=3, fontsize=9, loc="upper right")
    save(fig, "improve_chrf")


def fig_judges():
    import importlib.util

    spec = importlib.util.spec_from_file_location("lj", ROOT / "scripts/llm_judge.py")
    lj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lj)
    systems = [("medbot_plus_A", "plus_A, no RAG", "#5b8fd6"), ("medbot_raft+rag2", "RAFT + RAG", "#1f4e9c"),
               ("medbot_dpo2+rag2", "DPO + RAG", "#2e7d32")]
    judges = [("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"), ("gemini-3.1-flash-lite", "Gemini 3.1 Flash-Lite")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, (j, title) in zip(ax, judges):
        lj.MODEL, lj.CACHE = j, lj.OUT / f"cache_{j}.jsonl"
        f = lj.flatten("dpo|")
        n = f[["lang", "row"]].drop_duplicates().shape[0]
        for i, (s, label, c) in enumerate(systems):
            vals = [f[(f.system == s) & (f.lang == l)].score.mean() for l in LANGS]
            x = np.arange(3) + (i - 1) * 0.26
            a.bar(x, vals, 0.26, color=c, label=label)
            for xx, v in zip(x, vals):
                a.text(xx, v + 0.04, f"{v:.2f}", ha="center", fontsize=8)
        a.set_xticks(range(3), ["English", "Russian", "Kazakh"])
        a.set(title=f"{title} ({n} q)", ylim=(1.5, 4.3))
    ax[0].set_ylabel("judge score 1–5")
    ax[0].legend(fontsize=9, loc="upper right")
    save(fig, "improve_judges")


def fig_invented():
    from invented_numbers import invented

    rows = []
    for label, folder, c in RUNS + [("RAFT + RAG + reranker", "medbot_raft_rag2rr05", "#7f9fd0")]:
        k = n = 0
        for lang in LANGS:
            f = sorted(glob.glob(str(ROOT / "results/harness" / folder / "*" / f"samples_medquad_heldout*_{lang}_*.jsonl")))
            for line in open(f[-1], encoding="utf-8"):
                k += bool(invented(json.loads(line)))
                n += 1
        rows.append((label, 100 * k / n, c))
    rows.sort(key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([r[0] for r in rows], [r[1] for r in rows], color=[r[2] for r in rows])
    for i, r in enumerate(rows):
        ax.text(r[1] + 0.3, i, f"{r[1]:.1f} %", va="center", fontsize=10)
    ax.set(xlabel="answers with an invented number, % (450 test q)", xlim=(0, 34))
    save(fig, "improve_invented")


if __name__ == "__main__":
    fig_val_curves()
    fig_chrf()
    fig_judges()
    fig_invented()
    print("figures ->", OUT)
