"""Continue training a medbot adapter with a validation curve and best-checkpoint selection.

    # stage A: one more pass over the original training rows, starting from medbot_old
    .venv\\Scripts\\python.exe scripts\\train_more.py --init models/medbot_qwen3_4b/lora_adapter ^
        --data orig --output models/medbot_plus_A --lr 1e-4
    # stage B: paraphrased questions + re-translated RU / KK answers (data/augment/*.jsonl)
    .venv\\Scripts\\python.exe scripts\\train_more.py --init models/medbot_plus_A/best_adapter ^
        --data aug --output models/medbot_plus_B --lr 1e-4

Data never touches the test set:
  train rows = all rows except the 10 % held-out (same split as medbot_old);
  validation = held-out rows MINUS the 150 test rows (and their translations) — used only for the validation-loss
  curve and for choosing the checkpoint; the test rows are not used at all.
Validation loss is computed every --eval-steps optimizer steps on a fixed sample of --val-size examples
(answer tokens only); the checkpoint with the lowest validation loss is copied to <output>/best_adapter.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "harness" / "tasks" / "medquad"))

AUG = ROOT / "data" / "augment"
# English paraphrases are not used (user's decision, 2026-12-01: stage B was worse on English)
PARA_LANGS = os.environ.get("PARA_LANGS", "ru,kk").split(",")
# re-translated answers: Kazakh only (the old Russian translations are already good; user, 2026-12-01)
TR_LANGS = os.environ.get("TR_LANGS", "kk").split(",")


def splits():
    """(train_rows, val_rows) as row indices of medqa.data.load_dataset()."""
    import numpy as np

    import utils  # harness/tasks/medquad/utils.py
    from datasets import load_dataset as hf_load
    from medqa.config import SEED
    from medqa.data import load_dataset

    df = load_dataset()
    order = np.random.default_rng(SEED).permutation(len(df))
    n = round(len(df) * 0.1)
    heldout, train = set(order[:n].tolist()), sorted(order[n:].tolist())
    ds = hf_load("parquet", data_files={"t": str(ROOT / "data/final/qa_en_ru_kk.parquet")})["t"]
    test_rows = set(utils._process(ds, "en", heldout=True)["row"][:150])
    val = sorted(r for r in utils.heldout_rows() if r not in test_rows)
    assert not test_rows & set(train) and not test_rows & set(val)
    return df, train, val, test_rows


def load_aug() -> tuple[dict, dict]:
    """paraphrases[(row, lang)] -> [question, ...]; answers[(row, lang)] -> re-translated RU / KK answer
    (only translations the checker accepted)."""
    para, ans = {}, {}
    f = AUG / "paraphrases.jsonl"
    if f.exists():
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            for p in r.get("paraphrases", []):
                if p and p.strip():
                    para.setdefault((r["row"], r["lang"]), []).append(p.strip())
    verdict = {}  # a row may have been checked more than once: the latest verdict wins
    f = AUG / "translations_checked.jsonl"
    if f.exists():
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            verdict[(r["row"], r["lang"])] = bool(r.get("accept"))
    ok = {k for k, v in verdict.items() if v}
    f = AUG / "translations.jsonl"
    if f.exists():
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            if (r["row"], r["lang"]) in ok and r["lang"] in TR_LANGS:
                ans[(r["row"], r["lang"])] = r["answer"]
    return para, ans


def build(df, rows, data: str) -> list[dict]:
    from medqa.data import col

    para, ans = load_aug() if data in ("aug", "mix") else ({}, {})
    out = []
    for r in rows:
        for lang in ("en", "ru", "kk"):
            q, a = df[col("question", lang)][r], df[col("answer", lang)][r]
            new = ans.get((r, lang))
            if new:
                a = new
            if data == "orig":
                out.append({"lang": lang, "question": q, "answer": a})
            elif data == "mix":  # every original question of all 3 languages (KK with the checked new answer)
                out.append({"lang": lang, "question": q, "answer": a})  # + one paraphrase for PARA_LANGS
                for p in (para.get((r, lang), [])[:1] if lang in PARA_LANGS else []):
                    out.append({"lang": lang, "question": p, "answer": a})
            else:  # aug: paraphrased question with the (improved) answer; rows with a new answer also as-is
                for p in (para.get((r, lang), [])[:1] if lang in PARA_LANGS else []):
                    out.append({"lang": lang, "question": p, "answer": a})
                if new:
                    out.append({"lang": lang, "question": q, "answer": a})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="adapter to continue from")
    p.add_argument("--data", choices=["orig", "aug", "mix"], required=True,
                   help="mix = orig (KK answers replaced by checked re-translations) + RU/KK paraphrases")
    p.add_argument("--output", required=True)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--eval-steps", type=int, default=600)
    p.add_argument("--val-size", type=int, default=600)
    p.add_argument("--max-examples", type=int, default=0, help="debug: limit training examples")
    a = p.parse_args()

    import random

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

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    out = ROOT / a.output
    ckpt = out / "checkpoints"
    df, train_rows, val_rows, test_rows = splits()
    train_ex = build(df, train_rows, a.data)
    if a.max_examples:
        train_ex = train_ex[: a.max_examples]
    rng = random.Random(SEED)
    val_ex = build(df, val_rows, "orig")
    rng.shuffle(val_ex)
    val_ex = val_ex[: a.val_size]
    print(f"train rows {len(train_rows)} → {len(train_ex)} examples ({a.data}); val {len(val_ex)} examples from "
          f"{len(val_rows)} held-out rows; test rows excluded: {len(test_rows)}", flush=True)

    model, tok = load_model(ROOT / a.init, 1024, for_inference=False)
    for name, prm in model.named_parameters():
        prm.requires_grad_("lora_" in name)
    FastModel.for_training(model)
    model.print_trainable_parameters()

    def texts(ex):
        return Dataset.from_list([{"text": chat_text(tok, build_messages(e["question"], e["lang"], answer=e["answer"]),
                                                     False)} for e in ex])

    train_ds, val_ds = texts(train_ex), texts(val_ex)
    seq_kw, tok_kw = _sft_kwargs(SFTConfig, SFTTrainer, 1024, tok)
    total = math.ceil(len(train_ds) / 8 * a.epochs)
    seq_kw["warmup_steps"] = max(1, round(total * 0.03))
    args = SFTConfig(output_dir=str(ckpt), dataset_text_field="text", per_device_train_batch_size=2,
                     gradient_accumulation_steps=4, per_device_eval_batch_size=2, num_train_epochs=a.epochs,
                     learning_rate=a.lr, lr_scheduler_type="cosine", logging_steps=20,
                     eval_strategy="steps", eval_steps=a.eval_steps, save_strategy="steps", save_steps=a.eval_steps,
                     save_total_limit=None, optim="adamw_8bit", gradient_checkpointing=True, seed=SEED,
                     report_to="none", dataset_num_proc=1, **seq_kw)
    trainer = SFTTrainer(model=model, train_dataset=train_ds, eval_dataset=val_ds, args=args, **tok_kw)
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    first = trainer.evaluate()  # validation loss of the starting adapter (step 0)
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
    report = {"init": a.init, "data": a.data, "train_examples": len(train_ex), "val_examples": len(val_ex),
              "lr": a.lr, "epochs": a.epochs, "train_metrics": metrics, "val_curve": evals, "best": best,
              "loss_log": [h for h in log if "loss" in h]}
    (out / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("best", best, "→", best_dir, flush=True)


if __name__ == "__main__":
    main()
