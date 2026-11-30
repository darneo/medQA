"""Inference latency / throughput / peak VRAM of base and medbot_new -> results/latency.json.

    .venv\\Scripts\\python.exe scripts\\measure_latency.py

Same settings as the evaluation (greedy, repetition penalty 1.1, max 768 new tokens), batch size 1,
3 questions per language, 1 warm-up question not counted. Hardware: RTX 5060 8 GB.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from medqa import medbot  # noqa: E402

QUESTIONS = [("en", "What are the symptoms of asthma?"), ("en", "How is type 2 diabetes treated?"),
             ("en", "Is cystic fibrosis inherited?"),
             ("ru", "Каковы симптомы астмы?"), ("ru", "Как лечат сахарный диабет 2 типа?"),
             ("ru", "Передаётся ли муковисцидоз по наследству?"),
             ("kk", "Демікпенің белгілері қандай?"), ("kk", "2 типті қант диабеті қалай емделеді?"),
             ("kk", "Муковисцидоз тұқым қуалай ма?")]
MODELS = {"base": "unsloth/Qwen3-4B-unsloth-bnb-4bit", "medbot_new": "models/medbot_train_full/lora_adapter"}


def main() -> None:
    """One model per process (the 8 GB GPU cannot hold two): python measure_latency.py [base|medbot_new]."""
    names = sys.argv[1:] or list(MODELS)
    if len(names) > 1:
        import subprocess
        for n in names:
            subprocess.run([sys.executable, __file__, n], check=True)
        return
    dst = ROOT / "results" / "latency.json"
    out = json.loads(dst.read_text(encoding="utf-8")) if dst.exists() else {}
    for name in names:
        path = MODELS[name]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model, tok = medbot.load_model(path if name == "base" else ROOT / path)
        load_s = time.perf_counter() - t0
        medbot.generate(model, tok, "What is asthma?", "en", max_new_tokens=32, temperature=0)  # warm-up
        recs = []
        for lang, q in QUESTIONS:
            torch.cuda.synchronize()
            t = time.perf_counter()
            ans = medbot.generate(model, tok, q, lang, max_new_tokens=768, temperature=0)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
            n = len(tok(ans, add_special_tokens=False).input_ids)
            recs.append({"lang": lang, "seconds": round(dt, 2), "new_tokens": n, "tok_per_s": round(n / dt, 1)})
        out[name] = {"load_seconds": round(load_s, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                     "mean_seconds_per_answer": round(sum(r["seconds"] for r in recs) / len(recs), 1),
                     "mean_tokens_per_answer": round(sum(r["new_tokens"] for r in recs) / len(recs)),
                     "tokens_per_second": round(sum(r["new_tokens"] for r in recs) / sum(r["seconds"] for r in recs), 1),
                     "per_question": recs, "gpu": torch.cuda.get_device_name(0)}
        print(name, {k: v for k, v in out[name].items() if k != "per_question"}, flush=True)
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
