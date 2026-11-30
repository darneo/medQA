"""Live demo: question -> chat template -> tokens -> answer + confidence, base vs medbot side by side.

    .venv\\Scripts\\python.exe scripts\\demo.py "Демікпенің белгілері қандай?" --lang kk
    .venv\\Scripts\\python.exe scripts\\demo.py "What is the best treatment for gout?" --lang en --base

Shows every pipeline step required at the defense:
  1. the raw question and the language-specific system prompt;
  2. the rendered Qwen3 chat template and its token IDs (first / last tokens, length, attention mask);
  3. the generated answer (greedy, repetition penalty 1.1, max 768 new tokens);
  4. confidence = mean probability of the generated tokens, and the share of low-confidence tokens (p < 0.5).
With --base the adapter is disabled for a second pass, so base Qwen3-4B answers the same prompt.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ADAPTER = ROOT / "models" / "medbot_train_full" / "lora_adapter"


LAST_LOOP_CUT = {"value": False}  # set by run(): True if a repetition loop was stopped and trimmed


def run(model, tok, prompt: str, lang: str, max_new_tokens: int,
        stop_loops: bool = True) -> tuple[str, float, float, int, float]:
    """Greedy answer + confidence. stop_loops: stop and trim repetition loops (medqa/antiloop.py)."""
    import torch
    from transformers import StoppingCriteriaList

    from medqa.antiloop import loop_stopper, trim_loop
    from medqa.text import localize_emergency, strip_think

    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    plen = enc["input_ids"].shape[1]
    extra = {"stopping_criteria": StoppingCriteriaList([loop_stopper(plen)])} if stop_loops else {}
    t = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1,
                             output_scores=True, return_dict_in_generate=True,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id, **extra)
    dt = time.perf_counter() - t
    new = out.sequences[0][plen:].tolist()
    probs = [torch.softmax(s[0].float(), -1)[i].item() for s, i in zip(out.scores, new)]
    cut = False
    if stop_loops:
        new, cut = trim_loop(new)
        probs = probs[:len(new)]
    LAST_LOOP_CUT["value"] = cut
    text = localize_emergency(strip_think(tok.decode(new, skip_special_tokens=True)), lang).rstrip(" ,;-–")
    if cut:
        text += " …"
    low = sum(p < 0.5 for p in probs) / max(len(probs), 1)
    return text, sum(probs) / max(len(probs), 1), low, len(new), dt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--lang", choices=["en", "ru", "kk"], required=True)
    p.add_argument("--base", action="store_true", help="also answer with the base model (adapter disabled)")
    p.add_argument("--max-new-tokens", type=int, default=768)
    a = p.parse_args()

    from medqa import medbot
    from medqa.prompts import build_messages

    messages = build_messages(a.question, a.lang)
    print("=" * 80, "\n1. INPUT\n", f"question [{a.lang}]: {a.question}\n system prompt: {messages[0]['content']}")

    model, tok = medbot.load_model(ADAPTER)
    prompt = medbot.chat_text(tok, messages, add_generation_prompt=True)
    enc = tok(prompt, add_special_tokens=False)
    ids = enc["input_ids"]
    q_ids = tok(a.question, add_special_tokens=False)["input_ids"]
    print("=" * 80, "\n2. PREPROCESSING / TOKENIZATION (Qwen3 byte-level BPE, vocab", len(tok), ")")
    print(prompt)
    print(f" prompt length: {len(ids)} tokens; attention mask = {sum(enc['attention_mask'])} ones (no padding at batch 1)")
    print(f" question alone: {len(q_ids)} tokens -> {[tok.decode([i]) for i in q_ids][:20]}")
    print(f" token IDs (first 12): {ids[:12]} ... (last 6): {ids[-6:]}")

    passes = [("medbot_new (Qwen3-4B + QLoRA)", None)]
    if a.base:
        passes.append(("base Qwen3-4B (adapter disabled)", "base"))
    for name, kind in passes:
        if kind == "base":
            ctx = model.disable_adapter()
            ctx.__enter__()
        text, conf, low, n, dt = run(model, tok, prompt, a.lang, a.max_new_tokens)
        if kind == "base":
            ctx.__exit__(None, None, None)
        print("=" * 80, f"\n3. PREDICTION — {name}\n")
        print(text)
        print(f"\n4. CONFIDENCE: mean token probability {conf:.2f}; tokens with p < 0.5: {low:.0%}; "
              f"{n} tokens in {dt:.1f} s ({n / dt:.1f} tok/s)")
    print("=" * 80, "\nResearch prototype — not medical advice.")


if __name__ == "__main__":
    main()
