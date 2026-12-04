"""DPO against made-up numbers: teach medbot_raft to prefer the reference answer over its own answer with invented
figures ("1 in 20,000 newborns" where the NIH text says "prevalence is unknown").

Why: RAFT answers keep the right structure but invent numbers when the needed passage is not in the context
(results/harness/compare_A_vs_raft_rr05.md). SFT does not punish a wrong number more than any other token; DPO does:
the loss directly lowers the probability of the model's own wrong answer relative to the reference.

    # 1) RAFT answers on TRAINING prompts (data/raft/train.jsonl: same contexts as RAFT training, kinds
    #    "distractors" and "none" = the own answer is not in the prompt), batched greedy → data/dpo/gen.jsonl
    .venv\\Scripts\\python.exe scripts\\dpo.py gen --n 3000
    # 2) pairs: rejected = model answer with a number found neither in the reference, the question nor the context
    #    (or a very low chrF), chosen = reference answer → data/dpo/{train,val}.jsonl
    .venv\\Scripts\\python.exe scripts\\dpo.py pairs
    # 3) DPO (sigmoid + small SFT term on the chosen answer); reference model = a frozen copy of the RAFT adapter
    .venv\\Scripts\\python.exe scripts\\dpo.py train --init models/medbot_raft/best_adapter --output models/medbot_dpo

No test leakage: prompts and distractors come from data/raft/train.jsonl (training rows only).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "data" / "dpo"
RAFT_TRAIN = ROOT / "data" / "raft" / "train.jsonl"
# questions where invented numbers / facts are typical (prevalence, inheritance, genes)
FOCUS = re.compile(r"how many|сколько|қанша|inherit|наслед|тұқым|gene|ген", re.I)
NUM = re.compile(r"\d+(?:[ ,. ]\d+)*")


def numbers(text: str) -> set[str]:
    """Numbers in a canonical form: '20,000' / '20 000' → '20000', '0,5' / '0.5' → '0.5'."""
    out = set()
    for m in NUM.findall(text):
        parts = re.split(r"[ ,. ]", m)
        s = parts[0]
        for p in parts[1:]:
            s += p if len(p) == 3 else "." + p  # 3-digit group = thousands separator, else decimal
        out.add(s.lstrip("0") or "0")
    return out


def prompt_text(tok, e: dict) -> str:
    from medqa.medbot import chat_text
    from medqa.prompts import build_messages
    from medqa.rag import format_context

    ctx = format_context(e["context"]) if e["context"] else None
    return chat_text(tok, build_messages(e["question"], e["lang"], context=ctx), True)


# ---------------------------------------------------------------- 1) generation


def gen(a) -> None:
    import torch

    from medqa.medbot import load_model, strip_think

    rng = random.Random(1234)
    ex = [json.loads(x) for x in RAFT_TRAIN.open(encoding="utf-8")]
    ex = [e for e in ex if e["kind"] in ("distractors", "none")]
    focus = [e for e in ex if FOCUS.search(e["question"]) or numbers(e["answer"])]
    fid = {id(e) for e in focus}
    other = [e for e in ex if id(e) not in fid]
    rng.shuffle(focus); rng.shuffle(other)
    n_other = int(a.n * a.other_share)
    pick = focus[: a.n - n_other] + other[:n_other]
    rng.shuffle(pick)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "gen.jsonl"
    done = {(json.loads(x)["row"], json.loads(x)["lang"]) for x in path.open(encoding="utf-8")} if path.exists() else set()
    pick = [e for e in pick if (e["row"], e["lang"]) not in done]
    print(f"to generate {len(pick)} (already {len(done)}), focus pool {len(focus)}", flush=True)

    model, tok = load_model(ROOT / a.init, a.max_seq)
    tok.padding_side = "left"
    pick.sort(key=lambda e: len(prompt_text(tok, e)))  # similar lengths in a batch → less padding
    t0, n = time.time(), 0
    with path.open("a", encoding="utf-8") as f:
        for i in range(0, len(pick), a.batch):
            batch = pick[i: i + a.batch]
            enc = tok([prompt_text(tok, e) for e in batch], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, repetition_penalty=1.1,
                                     pad_token_id=tok.pad_token_id)
            for e, o in zip(batch, out):
                text = strip_think(tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)).strip()
                f.write(json.dumps({**e, "model": text}, ensure_ascii=False) + "\n")
            f.flush()
            n += len(batch)
            el = time.time() - t0
            print(f"{n}/{len(pick)} {el / 60:.1f} min, eta {el / n * (len(pick) - n) / 60:.0f} min", flush=True)


# ---------------------------------------------------------------- 2) pairs


def pairs(a) -> None:
    from sacrebleu.metrics import CHRF

    chrf = CHRF()
    rows = [json.loads(x) for x in (OUT / "gen.jsonl").open(encoding="utf-8")]
    keep, stats = [], {"total": len(rows), "invented_number": 0, "low_chrf": 0}
    for e in rows:
        allowed = numbers(e["answer"]) | numbers(e["question"]) | numbers(
            " ".join(p["answer"] + " " + p["question"] for p in e["context"]))
        invented = sorted(numbers(e["model"]) - allowed)
        # not "invented facts": small counts / list items (one copy, type 2) and the standard inheritance odds
        inherit = re.search(r"inherit|наслед|тұқым", e["question"], re.I)
        invented = [x for x in invented if not (x.replace(".", "").isdigit() and float(x) < 4)
                    and not (inherit and x in ("25", "50", "75"))]
        score = chrf.sentence_score(e["model"], [e["answer"]]).score
        if not e["model"] or e["model"].strip() == e["answer"].strip():
            continue
        if invented:
            stats["invented_number"] += 1
        elif score < a.low_chrf:
            stats["low_chrf"] += 1
        else:
            continue
        keep.append({**e, "invented": invented, "chrf": round(score, 1)})
    rng = random.Random(1234)
    rng.shuffle(keep)
    n_val = max(20, len(keep) // 20)
    for split, part in (("val", keep[:n_val]), ("train", keep[n_val:])):
        with (OUT / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for e in part:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    by_lang = {l: sum(e["lang"] == l for e in keep) for l in ("en", "ru", "kk")}
    stats.update(pairs=len(keep), train=len(keep) - n_val, val=n_val, by_lang=by_lang)
    (OUT / "pairs_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------- 3) training


def train(a) -> None:
    import numpy as np
    import torch
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    from unsloth import FastModel, PatchDPOTrainer

    from medqa.config import SEED
    from medqa.medbot import chat_text, load_model
    from medqa.prompts import build_messages
    from medqa.rag import format_context

    PatchDPOTrainer()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    out = ROOT / a.output
    model, tok = load_model(ROOT / a.init, a.max_seq, for_inference=False)
    # DPOTrainer copies the loaded adapter into a frozen "ref" adapter → reference = RAFT, not base Qwen
    for name, prm in model.named_parameters():
        prm.requires_grad_("lora_" in name)
    FastModel.for_training(model)
    eos = tok.eos_token
    print("eos", repr(eos), "trainable", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)

    def rows(split):
        data = []
        for e in map(json.loads, (OUT / f"{split}.jsonl").open(encoding="utf-8")):
            ctx = format_context(e["context"]) if e["context"] else None
            p = chat_text(tok, build_messages(e["question"], e["lang"], context=ctx), True)
            done = lambda ans: chat_text(tok, build_messages(e["question"], e["lang"], answer=ans, context=ctx),
                                         False)[len(p):].rstrip("\n")
            data.append({"prompt": p, "chosen": done(e["answer"]), "rejected": done(e["model"])})
        if a.max_pairs and split == "train":
            data = data[: a.max_pairs]
        return Dataset.from_list(data)

    train_ds, val_ds = rows("train"), rows("val")
    print(f"train {len(train_ds)} pairs, val {len(val_ds)}", flush=True)
    print("example chosen tail:", repr(train_ds[0]["chosen"][-30:]), flush=True)
    steps = math.ceil(len(train_ds) / 8 * a.epochs)
    args = DPOConfig(output_dir=str(out / "checkpoints"), per_device_train_batch_size=1,
                     gradient_accumulation_steps=8, per_device_eval_batch_size=1, num_train_epochs=a.epochs,
                     learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=max(1, round(steps * 0.05)),
                     logging_steps=10, eval_strategy="steps", eval_steps=a.eval_steps, save_strategy="steps",
                     save_steps=a.eval_steps, optim="adamw_8bit", gradient_checkpointing=True, seed=SEED,
                     report_to="none", beta=a.beta, max_length=a.max_seq, loss_type=["sigmoid", "sft"],
                     loss_weights=[1.0, a.sft_weight], precompute_ref_log_probs=True, dataset_num_proc=1)
    trainer = DPOTrainer(model=model, ref_model=None, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tok)
    first = trainer.evaluate()
    print("start", first, flush=True)
    metrics = trainer.train().metrics
    last = trainer.evaluate()
    model.save_pretrained(str(out / "last_adapter"), selected_adapters=["default"])
    tok.save_pretrained(str(out / "last_adapter"))
    best_dir = out / "best_adapter"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    shutil.copytree(out / "last_adapter", best_dir)
    report = {"init": a.init, "pairs": len(train_ds), "val": len(val_ds), "beta": a.beta, "lr": a.lr,
              "sft_weight": a.sft_weight, "epochs": a.epochs, "start": first, "end": last, "train_metrics": metrics,
              "log": trainer.state.log_history}
    (out / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("end", last, "→", best_dir, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--init", default="models/medbot_raft/best_adapter")
    g.add_argument("--n", type=int, default=3000)
    g.add_argument("--other-share", type=float, default=0.25, help="share of non-focus questions")
    g.add_argument("--batch", type=int, default=8)
    g.add_argument("--max-new", type=int, default=400)
    g.add_argument("--max-seq", type=int, default=2048)
    q = sub.add_parser("pairs")
    q.add_argument("--low-chrf", type=float, default=20.0)
    t = sub.add_parser("train")
    t.add_argument("--init", default="models/medbot_raft/best_adapter")
    t.add_argument("--output", default="models/medbot_dpo")
    t.add_argument("--lr", type=float, default=5e-6)
    t.add_argument("--beta", type=float, default=0.1)
    t.add_argument("--sft-weight", type=float, default=0.2)
    t.add_argument("--epochs", type=float, default=1.0)
    t.add_argument("--max-seq", type=int, default=2048)
    t.add_argument("--eval-steps", type=int, default=50)
    t.add_argument("--max-pairs", type=int, default=0)
    a = p.parse_args()
    {"gen": gen, "pairs": pairs, "train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
