"""RAFT (Retrieval-Augmented Fine-Tuning): teach medbot to answer WITH retrieved context, so RAG stops hurting it.

Old RAG made medbot worse (EN chrF 48.9 → 43.0): the model was never trained with a context block and copied
neighbouring, wrong answers. RAFT trains it on the same prompt it gets at inference (build_messages(context=...)),
with a mix of contexts (Zhang et al., 2024, "RAFT: Adapting Language Model to Domain Specific RAG"):
  oracle      — the row's own answer + 2 distractors in random order (learn to use the right passage);
  distractors — 3 retrieved passages of OTHER rows only (learn to ignore near-misses; this is exactly the
                heldout_rag2hidden test setting, where the own answer is always hidden);
  none        — no context (keep the plain medbot behaviour).
The target is always the reference answer of the row; in training, RU / KK answers that were re-translated and
accepted by the checker (data/augment/, same as stage B) replace the old machine translation. Validation keeps the
original answers (the test references are original too). Distractor passages come from the RAG v2 index (original).

    # 1) contexts with RAG v2 (needs data/rag2_index: python -m medqa.rag2 build) → data/raft/{train,val}.jsonl
    .venv\\Scripts\\python.exe scripts\\raft.py data [--device cuda] [--max-rows N]
    # 2) training from an adapter, validation curve + best checkpoint (as scripts/train_more.py)
    .venv\\Scripts\\python.exe scripts\\raft.py train --init models/medbot_plus_A/best_adapter --output models/medbot_raft
    # 3) evaluation: run_harness.py --models medbot_raft --suite heldout_rag2hidden (and --suite heldout without RAG)

No test leakage: training and validation rows come from scripts/train_more.splits(); distractors are taken only
from training rows, so a test answer never appears in a training prompt. Validation uses the distractors-only
setting (the test setting).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT_DIR = ROOT / "data" / "raft"
LANGS = ("en", "ru", "kk")
MIX = {"oracle": 0.4, "distractors": 0.4, "none": 0.2}
K = 3


def build_data(device: str | None, max_rows: int, index_dir: str | None) -> None:
    from medqa.config import SEED
    from medqa.data import col
    from medqa.rag2 import RAG2_INDEX_DIR, RAG2Index
    from train_more import load_aug, splits  # read-only import: same split and checked translations as A / B

    df, train_rows, val_rows, test_rows = splits()
    _, fixed = load_aug()  # re-translated RU / KK answers the checker accepted (data/augment/)
    pool = set(train_rows)  # distractors: training rows only (never test / validation answers)
    rng = random.Random(SEED)
    if max_rows:
        train_rows = rng.sample(train_rows, min(max_rows, len(train_rows)))
        val_rows = rng.sample(val_rows, min(max(max_rows // 10, 1), len(val_rows)))
    index = RAG2Index(index_dir or RAG2_INDEX_DIR, device=device or "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split, rows, kinds in (("train", train_rows, MIX), ("val", val_rows, {"distractors": 1.0})):
        queries, meta = [], []
        for r in rows:
            for lang in LANGS:
                q, a = str(df[col("question", lang)][r]).strip(), str(df[col("answer", lang)][r]).strip()
                if split == "train" and (r, lang) in fixed:  # validation keeps the original answers, like the test
                    a = fixed[(r, lang)].strip()
                kind = rng.choices(list(kinds), weights=list(kinds.values()))[0]
                meta.append({"row": int(r), "lang": lang, "kind": kind, "question": q, "answer": a})
                queries.append((q, lang))
        hits = index.search_many(queries, k=K + 6, hide_rows=[m["row"] for m in meta])
        n_ctx = 0
        with (OUT_DIR / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for m, h in zip(meta, hits):
                h = [x for x in h if x["row"] in pool and x["row"] not in test_rows]
                passages = [{"question": x["question"], "answer": x["answer"], "row": x["row"]} for x in h]
                if m["kind"] == "oracle":
                    passages = passages[: K - 1]
                    passages.insert(rng.randrange(len(passages) + 1),
                                    {"question": m["question"], "answer": m["answer"], "row": m["row"]})
                elif m["kind"] == "distractors":
                    passages = passages[:K]
                else:
                    passages = []
                n_ctx += bool(passages)
                f.write(json.dumps({**m, "context": passages}, ensure_ascii=False) + "\n")
        n_fixed = sum(1 for m in meta if split == "train" and (m["row"], m["lang"]) in fixed)
        print(f"{split}: corrected RU / KK answers used {n_fixed}", flush=True)
        print(f"{split}: {len(meta)} examples ({len(rows)} rows × 3 languages), with context {n_ctx}", flush=True)


def load(split: str) -> list[dict]:
    return [json.loads(x) for x in (OUT_DIR / f"{split}.jsonl").open(encoding="utf-8")]


def train(a) -> None:
    import numpy as np
    import torch
    from datasets import Dataset
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel
    from unsloth.chat_templates import train_on_responses_only

    from medqa.config import SEED
    from medqa.medbot import _sft_kwargs, chat_text, load_model
    from medqa.prompts import build_messages
    from medqa.rag import format_context

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    out = ROOT / a.output
    ckpt = out / "checkpoints"
    train_ex, val_ex = load("train"), load("val")
    if a.max_examples:
        train_ex = train_ex[: a.max_examples]
    random.Random(SEED).shuffle(val_ex)
    val_ex = val_ex[: a.val_size]
    print(f"train {len(train_ex)} examples, val {len(val_ex)} (distractors only)", flush=True)

    model, tok = load_model(ROOT / a.init, a.max_seq, for_inference=False)
    for name, prm in model.named_parameters():
        prm.requires_grad_("lora_" in name)
    FastModel.for_training(model)

    def texts(ex):
        return Dataset.from_list([{"text": chat_text(tok, build_messages(
            e["question"], e["lang"], answer=e["answer"],
            context=format_context(e["context"]) if e["context"] else None), False)} for e in ex])

    train_ds, val_ds = texts(train_ex), texts(val_ex)
    seq_kw, tok_kw = _sft_kwargs(SFTConfig, SFTTrainer, a.max_seq, tok)
    total = math.ceil(len(train_ds) / 8 * a.epochs)
    seq_kw["warmup_steps"] = max(1, round(total * 0.03))
    args = SFTConfig(output_dir=str(ckpt), dataset_text_field="text", per_device_train_batch_size=1,
                     gradient_accumulation_steps=8, per_device_eval_batch_size=1, num_train_epochs=a.epochs,
                     learning_rate=a.lr, lr_scheduler_type="cosine", logging_steps=20,
                     eval_strategy="steps", eval_steps=a.eval_steps, save_strategy="steps", save_steps=a.eval_steps,
                     save_total_limit=None, optim="adamw_8bit", gradient_checkpointing=True, seed=SEED,
                     report_to="none", dataset_num_proc=1, **seq_kw)
    trainer = SFTTrainer(model=model, train_dataset=train_ds, eval_dataset=val_ds, args=args, **tok_kw)
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    first = trainer.evaluate()
    print("start val loss", first, flush=True)
    resume = get_last_checkpoint(str(ckpt)) if ckpt.exists() else None
    metrics = trainer.train(resume_from_checkpoint=resume).metrics
    last = trainer.evaluate()
    model.save_pretrained(str(out / "last_adapter"))
    tok.save_pretrained(str(out / "last_adapter"))

    log = trainer.state.log_history
    evals = [{"step": 0, "eval_loss": first["eval_loss"]}] + [h for h in log if "eval_loss" in h]
    evals.append({"step": trainer.state.global_step, "eval_loss": last["eval_loss"]})
    best = min(evals[1:], key=lambda h: h["eval_loss"])
    best_dir = out / "best_adapter"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    if best["step"] == trainer.state.global_step:
        shutil.copytree(out / "last_adapter", best_dir)
    else:
        shutil.copytree(ckpt / f"checkpoint-{best['step']}", best_dir)
        tok.save_pretrained(str(best_dir))
    report = {"init": a.init, "mix": MIX, "train_examples": len(train_ex), "val_examples": len(val_ex),
              "lr": a.lr, "epochs": a.epochs, "max_seq": a.max_seq, "train_metrics": metrics, "val_curve": evals,
              "best": best, "loss_log": [h for h in log if "loss" in h]}
    (out / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("best", best, "→", best_dir, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--device", default=None)
    d.add_argument("--index", default=None, help="RAG v2 index dir (default data/rag2_index)")
    d.add_argument("--max-rows", type=int, default=0, help="debug: sample N training rows")
    t = sub.add_parser("train")
    t.add_argument("--init", required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--epochs", type=float, default=1.0)
    t.add_argument("--max-seq", type=int, default=2048, help="3 passages × 700 chars + answer")
    t.add_argument("--eval-steps", type=int, default=600)
    t.add_argument("--val-size", type=int, default=600)
    t.add_argument("--max-examples", type=int, default=0)
    a = p.parse_args()
    if a.cmd == "data":
        build_data(a.device, a.max_rows, a.index)
    else:
        train(a)


if __name__ == "__main__":
    main()
