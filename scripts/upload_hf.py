"""Upload the 30.11-05.12 LoRA adapters and the RAFT / DPO training data to Hugging Face.

    .venv\\Scripts\\python.exe scripts\\upload_hf.py

Needs a Hugging Face login (`huggingface-cli login`). Only adapter files go up (no optimizer states / checkpoints).
"""
from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
MODEL_REPO = "dARYNel/qwen3-4b-medQA-adapters"
DATA_REPO = "dARYNel/medQA-raft-dpo-data"
ADAPTERS = {  # folder in the repo: (local adapter, description)
    "plus_A": ("models/medbot_plus_A/best_adapter", "stage A: medbot_old + 1 more epoch on the training rows"),
    "plus_B": ("models/medbot_plus_B/best_adapter", "stage B: plus_A + RU/KK question paraphrases"),
    "raft": ("models/medbot_raft/best_adapter", "RAFT: plus_A trained with retrieved RAG v2 context (final system with RAG v2)"),
    "dpo": ("models/medbot_dpo/best_adapter", "DPO v1 from RAFT (lr 5e-6, 1 epoch) - almost no change"),
    "dpo2": ("models/medbot_dpo2/best_adapter", "DPO v2 from RAFT (lr 5e-5, 2 epochs) against invented numbers"),
}
FILES = ["adapter_model.safetensors", "adapter_config.json", "chat_template.jinja", "tokenizer.json",
         "tokenizer_config.json"]


def card() -> str:
    rows = "\n".join(f"| `{k}/` | {d} |" for k, (_, d) in ADAPTERS.items())
    return f"""---
base_model: unsloth/Qwen3-4B-unsloth-bnb-4bit
library_name: peft
language: [en, ru, kk]
tags: [medical, question-answering, lora, qlora, raft, dpo, kazakh]
license: apache-2.0
---

# medQA adapters: continued training, RAFT and DPO (Qwen3-4B, EN / RU / KK)

LoRA adapters (r = alpha = 16, all projections) for `unsloth/Qwen3-4B-unsloth-bnb-4bit`, trained on MedQuAD
(NIH) answers in English plus machine-translated Russian and Kazakh. All start from `medbot_old`
([dARYNel/qwen3-4b-medQA-kklang](https://huggingface.co/dARYNel/qwen3-4b-medQA-kklang)), so the 450 held-out test
questions were never seen in training. Code, results and the report: https://github.com/darneo/medQA
(`docs/PROGRESS_REPORT.md`).

| folder | model |
|---|---|
{rows}

**Recommended:** `raft/` with RAG v2 retrieval in the system prompt (`medqa/rag2.py`): best LLM-judge score
(3.22 / 2.79 on 1-5, two Gemini Flash-Lite judges). `dpo2/` has the best chrF in EN / RU and the fewest invented
numbers (19.1 %), but is worse in Kazakh by the judges.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("unsloth/Qwen3-4B-unsloth-bnb-4bit", device_map="auto")
model = PeftModel.from_pretrained(base, "{MODEL_REPO}", subfolder="raft")
tok = AutoTokenizer.from_pretrained("{MODEL_REPO}", subfolder="raft")
```

Not a medical tool: 29-39 % of answers still contain a false medical fact (LLM judges).
"""


def main() -> None:
    api = HfApi()
    api.create_repo(MODEL_REPO, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=card().encode("utf-8"), path_in_repo="README.md", repo_id=MODEL_REPO)
    for name, (local, _) in ADAPTERS.items():
        api.upload_folder(folder_path=str(ROOT / local), path_in_repo=name, repo_id=MODEL_REPO,
                          allow_patterns=FILES, commit_message=f"Add {name} adapter")
        report = ROOT / Path(local).parent / "train_report.json"
        api.upload_file(path_or_fileobj=str(report), path_in_repo=f"{name}/train_report.json", repo_id=MODEL_REPO)
        print("uploaded", name, flush=True)

    api.create_repo(DATA_REPO, repo_type="dataset", exist_ok=True)
    readme = """---
language: [en, ru, kk]
tags: [medical, raft, dpo]
---

# medQA RAFT and DPO training data

From https://github.com/darneo/medQA (MedQuAD, NIH; RU/KK machine-translated, part of KK re-translated by Gemma 4 31B).

- `raft/train.jsonl`, `raft/val.jsonl` - chat examples with RAG v2 context: 40 % own answer + 2 distractors,
  40 % distractors only, 20 % no context (`scripts/raft.py data`). Test rows excluded.
- `dpo/gen.jsonl` - RAFT answers on 3 000 training prompts; `dpo/train.jsonl`, `dpo/val.jsonl` - 964 preference
  pairs (chosen = NIH reference, rejected = answer with an invented number or chrF < 20) (`scripts/dpo.py`).
"""
    api.upload_file(path_or_fileobj=readme.encode("utf-8"), path_in_repo="README.md", repo_id=DATA_REPO,
                    repo_type="dataset")
    for sub in ("raft", "dpo"):
        api.upload_folder(folder_path=str(ROOT / "data" / sub), path_in_repo=sub, repo_id=DATA_REPO,
                          repo_type="dataset", commit_message=f"Add {sub} data")
        print("uploaded data", sub, flush=True)
    print(json.dumps({"model": f"https://huggingface.co/{MODEL_REPO}",
                      "data": f"https://huggingface.co/datasets/{DATA_REPO}"}))


if __name__ == "__main__":
    main()
