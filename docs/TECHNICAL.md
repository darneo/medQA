# Technical documentation

Companion to [REPORT.md](REPORT.md) (what was found) — this file describes **how the system is built and how to
reproduce it**. Setup commands are in the [README](../README.md).

## 1. End-to-end pipeline

```
 Raw text (MedQuAD parquet: question / answer × EN, RU, KK)                       medqa/data.py
   │  cleaning: fillna(""), strip, drop rows incomplete in any language
   │  split by ROW before expanding to languages: 10 % held-out, seed 42           data.unseen_rows()
   ▼
 Chat rendering (Qwen3 template, thinking disabled)                                 medqa/prompts.py
   system = careful-assistant prompt in the question's language
   user = question · assistant = reference answer (training) / empty (inference)
   ▼
 Tokenization: Qwen3 byte-level BPE (151 k vocab) → token IDs + attention mask,
   truncation 1 024 tokens, right padding with EOS as pad token
   ▼
 Model input → Qwen3-4B (4-bit NF4, frozen) + LoRA adapters (bf16, trainable)      medqa/medbot.py
   36 decoder layers: RMSNorm → GQA self-attention (RoPE) → RMSNorm → SwiGLU MLP
   LoRA on q, k, v, o, gate, up, down: h = W x + (α / r) · B A x
   ▼
 Forward pass → logits over vocabulary (tied LM head) → softmax
   ▼
 Training: next-token cross-entropy on ANSWER tokens only (prompt tokens = −100)
   AdamW 8-bit, LR 2e-4 with decay, warm-up 3 %, batch 2 × 4 accumulation, 1 epoch
   ▼
 Evaluation: lm-evaluation-harness tasks → generate (greedy) → clean → metrics      harness/tasks/medquad/utils.py
   chrF, ROUGE-L, bge-m3 semantic similarity, language, repetition, advises doctor
   + paired bootstrap CI, manual annotation, LLM judge                              scripts/harness_report.py, llm_judge.py
   ▼
 Inference output: answer text, <think> stripped, 911 → 103 / 112 for RU / KK      medqa/text.py
```

Retrieval components (optional): `medqa/rag.py` embeds "question + first 600 characters of answer" for all 43 104
pairs with **bge-m3** (XLM-R, 1 024-d, cosine); the 3 nearest pairs of the same language are inserted into the system
prompt. `medqa/hopfield.py` stores the same pairs as patterns of a modern Hopfield network and retrieves an answer
instead of generating one.

## 2. Configuration

| item | value | where defined |
|---|---|---|
| base model | `unsloth/Qwen3-4B-unsloth-bnb-4bit` (4.0 B parameters, 36 layers, hidden 2 560, 32 query / 8 KV heads) | `medqa/config.py` |
| quantisation | 4-bit NF4 (bitsandbytes), compute in bf16 | `medqa/medbot.py: load_model` |
| LoRA | r 16, α 16, dropout 0, bias none, targets q/k/v/o/gate/up/down; 33 M trainable parameters (0.8 %) | `medqa/medbot.py: train`, `models/*/lora_adapter/adapter_config.json` |
| optimizer | AdamW 8-bit (bitsandbytes), no weight decay, gradient checkpointing | `medqa/medbot.py: train` |
| learning rate | stage 1: 2e-4, cosine decay; stage 2: 1e-4, linear decay; 3 % warm-up | same, `docs/REPORT_medbot.txt` |
| batch | per-device 2, gradient accumulation 4 (effective 8) | same |
| max sequence length | 1 024 tokens (2 048 did not fit in 8 GB) | same |
| loss | cross-entropy on assistant tokens only (`train_on_responses_only`) | same |
| epochs | 1 (stage 1: 4 850 steps; stage 2: 539 steps) | `models/medbot_train_full/train_report.json` |
| seed | 42 (data split, shuffling, torch, NumPy) | `medqa/config.py: SEED` |
| system prompts | one per language, fixed (the adapter depends on them) | `medqa/prompts.py: SYSTEM` |
| evaluation decoding | greedy, repetition penalty 1.1, max 512 new tokens (768 recommended, chosen on dev) | `harness/tasks/medquad/_medquad_base.yaml` |
| test set | first 150 of the seed-42 shuffled held-out rows per language (450 questions) | `harness/tasks/medquad/utils.py: _process` |
| dev set | held-out rows 150–249 per language (decoding selection only) | same, `DEV_START`, `DEV_SIZE` |

## 3. Data splits and leakage control

| split | rows | used for |
|---|---|---|
| train | 12 931 rows × 3 = 38 793 examples | stage 1 training (medbot_old) |
| held-out | 1 437 rows × 3 = 4 311 | validation loss (0.627); later stage 2 training (medbot_new) |
| clean held-out | 1 344 rows | 93 rows whose English question also occurs in train removed |
| test | 150 per language (450) | headline results |
| dev | 100 per language (300) | choosing generation settings, Hopfield threshold |

- The split is made over dataset rows **before** expanding to languages: the Russian and Kazakh translations of a
  test question never appear in training.
- 0 identical answers between train and test; exact-duplicate questions removed from test.
- 90 test questions concern diseases that never appear in training (`seen_focus = False`); results are reported
  separately for them.
- No checkpoint selection or hyperparameter tuning on the test rows. The decoding sweep ran on dev; only the
  winner was run once on test.

## 4. Experiment and checkpoint records

| model | weights | training record |
|---|---|---|
| medbot_old (held-out model) | `models/medbot_qwen3_4b/lora_adapter/` | `docs/REPORT_medbot.txt`, `results/medbot/validation_metrics.json` |
| **medbot_new** (final model) | `models/medbot_train_full/lora_adapter/` (+ `checkpoints/checkpoint-500`, `-539`) | `models/medbot_train_full/train_report.json` (loss every 10 steps) |
| merged 16-bit models | `models/medbot_merged_16bit/`, `models/medbot_merged_full_16bit/` | `scripts/merge_adapter.py` |
| Hopfield-QA | `models/hopfield/hopfield.pt` (W_Q, W_K, β ≈ 50.6) | `models/hopfield/train_report.json`, `meta.json` |

The reported final model is the last step of stage 2 (`checkpoint-539` = `lora_adapter`). Every evaluation run
stores its exact command line, model arguments and git hash in `results/harness/<model>/*/results_*.json`.

**Loading a checkpoint.** The base model downloads from Hugging Face on first use (~2.5 GB). The adapter weights
(`adapter_model.safetensors`, 132 MB) are not in git; get them from
[huggingface.co/dARYNel/qwen3-4b-medQA-kklang](https://huggingface.co/dARYNel/qwen3-4b-medQA-kklang) and place them
in the folder from the table. Then `medbot.load_model("<adapter folder>")` (Unsloth) or, in plain PEFT,
`AutoPeftModelForCausalLM.from_pretrained("<adapter folder>")`. The tokenizer and chat template are saved with the
adapter.

**External model dependencies.** bge-m3 (`BAAI/bge-m3`, downloaded automatically); Saluki 27B and LingSante GGUF
(`python -m medqa saluki download`, ~8 GB each) with a CUDA build of llama.cpp in `tools/llama_cpp/`.

## 5. Evaluation code

| what | file |
|---|---|
| task definitions (YAML) | `harness/tasks/medquad/*.yaml`, `harness/tasks/ru_kk_med/*.yaml` |
| answer cleaning + per-question metrics | `harness/tasks/medquad/utils.py: clean, process_results` |
| metric implementations | `medqa/evaluation.py` (ROUGE-L, repetition, advises doctor), sacrebleu `CHRF` (char 6-grams, β 2) |
| runner (model list, suites, batch sizes) | `scripts/run_harness.py` |
| tables, paired bootstrap CIs, per-question CSV | `scripts/harness_report.py` → `results/harness/SUMMARY.md` |
| error analysis examples | `scripts/error_analysis.py` → `docs/ERROR_ANALYSIS_EXAMPLES.md` |
| manual labels | `results/annotation/annotated_sample.csv`, rubric `docs/ANNOTATION.md` |
| LLM judge | `scripts/llm_judge.py` → `results/llm_judge/`, `docs/LLM_JUDGE.md` |
| latency / memory | `scripts/measure_latency.py` → `results/latency.json` |
| loss plots | `scripts/plot_training.py` → `docs/figures/` |

## 6. Environment and reproducibility

| | |
|---|---|
| hardware | Intel Core Ultra 7 265, 32 GB RAM, NVIDIA RTX 5060 8 GB, Windows 11 Pro |
| Python | 3.11 (uv virtual environment `.venv`) |
| key packages | torch 2.11.0+cu128, transformers 5.17.0, peft 0.22.0, unsloth 2026.11.9, trl, bitsandbytes, datasets 4.8.5, lm-eval 0.4.13, sacrebleu 2.6.0, sentence-transformers |
| requirement files | `requirements.txt` (CPU parts), `requirements-gpu.txt` (training / evaluation) |
| determinism | seed 42 everywhere; greedy decoding in evaluation; lm-eval `--seed 42`. 4-bit kernels on GPU are not bit-exact across hardware: expect differences of ±0.1–0.3 chrF |

## 7. Command-line interface

`python -m medqa <command> --help` lists all options.

| command | does |
|---|---|
| `data` | dataset statistics |
| `medbot chat --lang {en,ru,kk}` | interactive chat |
| `medbot test [--save]` | 6 smoke-test questions (language, advises doctor) |
| `medbot eval [--unseen-only] [--save]` | answer-token loss per language |
| `medbot train [--init-adapter DIR --rows unseen --lr 1e-4 --output DIR]` | QLoRA training |
| `medbot merge A B C --out DIR` | exact merge of shard adapters |
| `rag build` / `rag search "question" --lang ru` | build / query the bge-m3 index |
| `hopfield build / train / ask / eval / export` | Hopfield-QA memory, training, retrieval with confidence |
| `saluki download / serve / chat [--rag]` | GGUF models through llama-server (OpenAI-compatible API on :8080) |
