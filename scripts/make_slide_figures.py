"""Figures for the defense slides -> slides/figures/*.pdf (vector, for Overleaf / Beamer).

    .venv\\Scripts\\python.exe scripts\\make_slide_figures.py

Every number is read from result files (no hand-typed values except the multiple-choice table, copied from
results/harness/SUMMARY.md, and the decoding sweep from results/harness/decoding_sweep.csv).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sacrebleu  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from medqa.data import load_dataset, question_type  # noqa: E402

OUT = ROOT / "slides" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
C = {"base": "#9aa5b1", "medbot_old": "#5b8fd6", "medbot_new": "#1f4e9c", "saluki": "#e3a33b", "lingsante": "#c0504d"}
LBL = {"correct": "#2e7d32", "partially correct": "#9ccc65", "hallucination": "#d32f2f",
       "off-topic / evasive": "#ffb300", "degenerate": "#616161"}
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)


def answers() -> pd.DataFrame:
    d = pd.read_json(ROOT / "results/harness/per_question_answers.jsonl", lines=True)
    return d[(d.split == "test") & (d.variant == "medquad")]


def corpus_chrf(g: pd.DataFrame) -> float:
    return sacrebleu.corpus_chrf(list(g.answer.fillna("")), [list(g.ref)]).score


def fig_dataset():
    ds = load_dataset()
    qt = ds.question.map(question_type).value_counts().head(9)[::-1]
    cat = ds.category.value_counts()[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].barh(qt.index, qt.values, color="#1f4e9c")
    ax[0].set_title("Question type (rows)")
    ax[1].barh(cat.index, cat.values, color="#5b8fd6")
    ax[1].set_title("Source website (rows)")
    for a in ax:
        a.tick_params(labelsize=10)
    save(fig, "dataset")
    return ds


def fig_main(d):
    rows = []
    for m in ["base", "medbot_old", "medbot_full"]:
        for lang in ["en", "ru", "kk"]:
            rows.append((m, lang, corpus_chrf(d[(d.model == m) & (d.lang == lang)])))
    r = pd.DataFrame(rows, columns=["model", "lang", "chrf"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(3)
    for i, (m, name) in enumerate([("base", "base Qwen3-4B"), ("medbot_old", "medbot (held-out)"),
                                   ("medbot_full", "medbot_new (final)")]):
        v = r[r.model == m].set_index("lang").loc[["en", "ru", "kk"], "chrf"]
        b = ax.bar(x + (i - 1) * 0.27, v, 0.27, label=name, color=C[m.replace("medbot_full", "medbot_new")])
        ax.bar_label(b, fmt="%.1f", fontsize=10)
    ax.set_xticks(x, ["English", "Russian", "Kazakh"])
    ax.set_ylabel("chrF (corpus)")
    ax.set_ylim(0, 58)
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=10)
    save(fig, "main_result")


def fig_qtype(d, ds):
    qt = ds.question.map(question_type)
    d = d.assign(qtype=d.row.map(qt))
    rows = []
    for t, g in d[d.model.isin(["base", "medbot_full"])].groupby("qtype"):
        if (g.model == "base").sum() < 30:
            continue
        rows.append((t, g[g.model == "base"].chrf_s.mean(), g[g.model == "medbot_full"].chrf_s.mean(), (g.model == "base").sum()))
    r = pd.DataFrame(rows, columns=["t", "base", "medbot", "n"]).sort_values("medbot")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(r))
    ax.barh(y - 0.2, r.base, 0.4, color=C["base"], label="base")
    ax.barh(y + 0.2, r.medbot, 0.4, color=C["medbot_new"], label="medbot_new")
    ax.set_yticks(y, [f"{t} (n={n})" for t, n in zip(r.t, r.n)])
    ax.set_xlabel("mean sentence chrF, test set")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "question_type")


def fig_judge():
    mv = pd.read_csv(ROOT / "results/llm_judge/judge_majority_vote.csv")
    sub = set(mv[mv.system == "lingsante"].set_index(["lang", "row"]).index)
    mv = mv[[(l, r) in sub for l, r in zip(mv.lang, mv.row)]]
    order = [("base", "base Qwen3-4B"), ("medbot_full", "medbot_new 4B"), ("saluki", "Saluki 27B"),
             ("lingsante", "LingSante 124B")]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, (s, name) in enumerate(order):
        g = mv[mv.system == s]
        left = 0
        for lab, col in LBL.items():
            v = (g.label == lab).mean() * 100
            ax.barh(i, v, left=left, color=col, label=lab if i == 0 else None)
            if v >= 6:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", color="white", fontsize=10)
            left += v
        ax.text(101, i, f"{g.score.mean():.2f}", va="center", fontsize=11)
    ax.text(101, len(order) - 0.35, "score\n(1-5)", fontsize=9)
    ax.set_yticks(range(len(order)), [n for _, n in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("% of answers (majority vote of 3 LLM judges, 150 test questions)")
    ax.legend(frameon=False, ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(0.45, 1.2))
    save(fig, "judge")


def fig_judge_base_medbot():
    """Base vs medbot_new only, all 450 test questions, overall and per language (majority vote of 3 judges)."""
    mv = pd.read_csv(ROOT / "results/llm_judge/judge_majority_vote.csv")
    mv = mv[mv.system.isin(["base", "medbot_full"])]
    groups = [("all", "All 450"), ("en", "English"), ("ru", "Russian"), ("kk", "Kazakh")]
    rows = []
    for key, gname in groups:
        for s, sname in [("base", "base"), ("medbot_full", "medbot_new")]:
            g = mv[mv.system == s] if key == "all" else mv[(mv.system == s) & (mv.lang == key)]
            rows.append((f"{gname} · {sname}", g, s))
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ypos, y = [], 0.0
    for i, _ in enumerate(rows):
        ypos.append(y)
        y += 1.0 if i % 2 == 0 else 1.45  # gap between language groups
    # good answers in green; everything else (hallucination, off-topic, degenerate) as one neutral "other" bar,
    # so the bars still add up to 100 %
    parts = [("correct", LBL["correct"], "white"), ("partially correct", LBL["partially correct"], "#1b3d1d"),
             ("other (errors)", "#d9dde2", "#555555")]
    for (name, g, s), yy in zip(rows, ypos):
        vals = [(g.label == "correct").mean() * 100, (g.label == "partially correct").mean() * 100]
        vals.append(100 - sum(vals))
        left = 0
        for (lab, col, tc), v in zip(parts, vals):
            ax.barh(yy, v, left=left, height=0.8, color=col, label=lab if yy == 0 else None,
                    edgecolor="white", linewidth=0.5)
            if v >= 7:
                ax.text(left + v / 2, yy, f"{v:.0f}", ha="center", va="center", color=tc, fontsize=12,
                        fontweight="bold")
            left += v
        good = vals[0] + vals[1]
        ax.text(102, yy, f"{good:.0f} %", va="center", fontsize=13,
                fontweight="bold" if s == "medbot_full" else "normal",
                color=LBL["correct"] if s == "medbot_full" else "#333333")
    ax.text(102, -0.95, "correct +\npartially", fontsize=9, va="bottom")
    ax.set_yticks(ypos, [r[0] for r in rows], fontsize=12)
    for t, (_, _, s) in zip(ax.get_yticklabels(), rows):
        if s == "medbot_full":
            t.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel("% of answers · majority vote of 3 LLM judges · held-out test", fontsize=11)
    ax.legend(frameon=False, ncol=3, fontsize=11, loc="lower center", bbox_to_anchor=(0.4, 1.0),
              handlelength=1.2, columnspacing=1.0)
    save(fig, "judge_base_medbot")


def fig_metric_vs_judge():
    j = pd.read_csv(ROOT / "results/llm_judge/judge_test_gemini-3.5-flash-lite.csv")
    d = pd.read_json(ROOT / "results/harness/per_question_answers.jsonl", lines=True)
    d = d[(d.split == "test") & (d.variant == "medquad")].rename(columns={"model": "system"})
    m = j.merge(d[["system", "lang", "row", "chrf_s"]], on=["system", "lang", "row"])
    labs = list(LBL)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    data = [m[m.label == l].chrf_s for l in labs]
    bp = ax.boxplot(data, vert=True, patch_artist=True, showfliers=False, widths=0.6)
    for p, l in zip(bp["boxes"], labs):
        p.set_facecolor(LBL[l])
        p.set_alpha(0.8)
    ax.set_xticks(range(1, 6), [l.replace(" / ", "/\n").replace("partially ", "partially\n") for l in labs], fontsize=10)
    ax.set_ylabel("sentence chrF")
    ax.set_title("chrF cannot separate hallucinations from partially correct answers", fontsize=11)
    save(fig, "chrf_vs_judge")


def fig_bench():
    rows = [("MMedBench-RU", 77.3, 75.4, 74.2), ("KazMMLU Med RU", 43.4, 40.7, 40.7), ("KazMMLU Bio RU", 75.8, 73.0, 73.6),
            ("KazMMLU Bio KK", 52.8, 48.8, 48.9), ("MedQA-USMLE", 57.5, 57.5, 57.0), ("MedMCQA", 54.0, 48.5, 47.0),
            ("MMLU anatomy", 63.0, 65.2, 63.7), ("MMLU clin. knowl.", 73.5, 71.5, 70.5),
            ("MMLU coll. med.", 71.1, 69.9, 70.5), ("MMLU med. genetics", 73.0, 73.0, 75.0),
            ("MMLU prof. med.", 71.0, 66.0, 66.0)]
    r = pd.DataFrame(rows, columns=["b", "base", "old", "new"])
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(r))
    ax.bar(x - 0.2, r.base, 0.4, color=C["base"], label="base")
    ax.bar(x + 0.2, r.new, 0.4, color=C["medbot_new"], label="medbot_new")
    ax.set_xticks(x, r.b, rotation=35, ha="right", fontsize=10)
    ax.set_ylabel("accuracy %")
    ax.set_ylim(30, 85)
    ax.legend(frameon=False)
    save(fig, "benchmarks")


def fig_sweep():
    s = pd.read_csv(ROOT / "results/harness/decoding_sweep.csv").sort_values("chrF")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cols = ["#1f4e9c" if t == "len768" else "#9aa5b1" for t in s.tag]
    ax.barh(s.setting, s.chrF, color=cols)
    for i, v in enumerate(s.chrF):
        ax.text(v + 0.2, i, f"{v:.1f}", va="center", fontsize=10)
    ax.set_xlim(30, 45)
    ax.set_xlabel("mean sentence chrF on DEV (150 questions)")
    ax.tick_params(axis="y", labelsize=10)
    save(fig, "decoding_sweep")


def main():
    d = answers()
    ds = fig_dataset()
    fig_main(d)
    fig_qtype(d, ds)
    fig_judge()
    fig_judge_base_medbot()
    fig_metric_vs_judge()
    fig_bench()
    fig_sweep()
    for f in ["medbot_old_loss.png", "medbot_full_training.png", "phrasing_vs_meaning.png"]:
        shutil.copy(ROOT / "docs/figures" / f, OUT / f)
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
