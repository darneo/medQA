# medQA — trilingual medical question answering (EN / RU / KK)

Generative consumer-health question answering in **English, Russian and Kazakh**. A 4-billion-parameter LLM
(Qwen3-4B) is adapted with **QLoRA** on the MedQuAD dataset (NIH) and its machine translations, and compared with
the untrained base model, larger ready-made models (Saluki 27B, LingSante 124B-MoE), retrieval (RAG) and a
retrieval-only Hopfield network.

> Research prototype. Answers can be wrong (see the error analysis) and must not be used for diagnosis or treatment.

| document | contents |
|---|---|
| [docs/REPORT.md](docs/REPORT.md) | **project report**: task, data, model, training, evaluation, error analysis, limitations |
| [docs/TECHNICAL.md](docs/TECHNICAL.md) | pipeline diagram, configs, versions, reproducibility, checkpoint loading, CLI |
| [docs/DATASET_CARD.md](docs/DATASET_CARD.md) | dataset source, size, cleaning, splits, leakage checks |
| [docs/ANNOTATION.md](docs/ANNOTATION.md) | manual annotation rubric and results |
| [docs/LLM_JUDGE.md](docs/LLM_JUDGE.md) | LLM-as-a-judge evaluation (Gemini / Gemma), validated against the manual labels |
| [docs/ERROR_ANALYSIS_EXAMPLES.md](docs/ERROR_ANALYSIS_EXAMPLES.md) | correct and incorrect answers, selected by rule |
| [docs/DEFENSE_QA.md](docs/DEFENSE_QA.md) | answers to the expected defense questions |
| [docs/DEFENSE_SPEAKER_NOTES.md](docs/DEFENSE_SPEAKER_NOTES.md) | slide-by-slide speaker notes (EN + RU) and metric glossary |
| [docs/SLIDES_OUTLINE.md](docs/SLIDES_OUTLINE.md), [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) | 10-minute talk and live demo |
| [results/harness/SUMMARY.md](results/harness/SUMMARY.md) | all automatic metrics (lm-evaluation-harness) |

## Headline result (held-out test set, 450 questions = 150 per language)

| model | chrF EN / RU / KK | ROUGE-L (all) | semantic (all) |
|---|---|---|---|
| base Qwen3-4B (baseline, same prompt) | 34.3 / 28.2 / 17.9 | 0.102 | 0.762 |
| **medbot** (Qwen3-4B + QLoRA, never saw these rows) | **46.1 / 38.7 / 30.6** | **0.288** | **0.841** |

Paired difference medbot − base: **+12.0 chrF, 95 % CI [+10.2, +13.9]**; positive in every language. Larger
ready-made models (27B, 124B) score at the level of the base model. Details and the final model (`medbot_new`,
trained on all rows with the teacher's permission) are in the report.

## Repository structure

```
medqa/                    Python package (python -m medqa ...)
  config.py               paths and constants
  data.py                 dataset loading, train / held-out split (seed 42), question types
  prompts.py              system prompts per language (the adapter was trained with them)
  text.py                 answer cleaning: <think> removal, local emergency numbers (103 / 112), language check
  medbot.py               QLoRA training, chat, loss evaluation, adapter merging
  evaluation.py           metrics: language, ROUGE-L, chrF, truncation, repetition, advises doctor
  rag.py                  RAG: bge-m3 embedding index and similarity search
  hopfield.py             Hopfield-QA: modern Hopfield network over bge-m3 (retrieves stored answers)
  saluki.py               llama-server wrapper for GGUF models (Saluki, LingSante)
  cli.py                  command-line interface
harness/tasks/            lm-evaluation-harness tasks
  medquad/                MedQuAD en / ru / kk: test, dev, RAG, paraphrase variants + metrics (utils.py)
  ru_kk_med/              MMedBench-RU, KazMMLU (RU / KK) multiple choice
scripts/                  training helpers, evaluation runners, analysis and plotting
data/final/qa_en_ru_kk.parquet   dataset (EN original, RU / KK machine-translated)
data/paraphrased_questions.json  20 hand-paraphrased test questions × 3 languages
models/                   adapter configs, Hopfield weights, training reports (large weights: see below)
results/                  every metric file, per-question answers, judge outputs
docs/                     report, documentation, figures
notebooks/                side-by-side comparisons (base vs medbot, Saluki ± RAG)
```

## Setup

Windows 11, NVIDIA GPU with ≥ 8 GB VRAM (tested: RTX 5060 8 GB, CUDA 12.8), Python 3.11.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_gpu.ps1   # uv, Python 3.11, PyTorch CUDA, requirements
```

Manual alternative: install PyTorch with CUDA, then `pip install -r requirements-gpu.txt`. Tested versions:
torch 2.11.0+cu128, transformers 5.17.0, peft 0.22.0, unsloth 2026.11.9, datasets 4.8.5, lm-eval 0.4.13,
sacrebleu 2.6.0.

**Model weights.** The LoRA adapter (`adapter_model.safetensors`, ~132 MB) exceeds the GitHub file limit. Download it
from Hugging Face ([dARYNel/qwen3-4b-medQA-kklang](https://huggingface.co/dARYNel/qwen3-4b-medQA-kklang),
folder `lora_adapter/`) into `models/medbot_train_full/lora_adapter/` (final model) or
`models/medbot_qwen3_4b/lora_adapter/` (held-out model). The base model `unsloth/Qwen3-4B-unsloth-bnb-4bit`
downloads automatically.

Adapters of the later experiments (stage A / B, RAFT, DPO v1 / v2; see `docs/PROGRESS_REPORT.md`) are in
[dARYNel/qwen3-4b-medQA-adapters](https://huggingface.co/dARYNel/qwen3-4b-medQA-adapters), one folder each
(`plus_A/`, `plus_B/`, `raft/`, `dpo/`, `dpo2/`) → place into `models/medbot_<name>/best_adapter/`. The RAFT training
data (184 MB) is in [datasets/dARYNel/medQA-raft-dpo-data](https://huggingface.co/datasets/dARYNel/medQA-raft-dpo-data);
the DPO data is also in `data/dpo/`.

**Secrets.** No credentials are stored in the repository. The optional LLM judge reads `GEMINI_API_KEY` from a local
`.env` file, which is git-ignored.

## Data preparation

```powershell
python -m medqa data                     # dataset statistics
python scripts\get_benchmarks.py         # optional: MMedBench-RU, KazMMLU (CC BY-NC, not in git)
python -m medqa rag build                # optional: bge-m3 index for RAG (~4 min on GPU)
```

The train / held-out split is computed on the fly (`medqa/data.py`, 10 % of rows, seed 42), before expanding rows
to the three languages, so translations of one question never land in different splits.

## Training

```powershell
# stage 1 (held-out model): 12 931 rows × 3 languages, 1 epoch
python -m medqa medbot train
# stage 2 (final model medbot_new): continue on the remaining 1 437 rows
python -m medqa medbot train --init-adapter models/medbot_qwen3_4b/lora_adapter --rows unseen --output models/medbot_train_full --lr 1e-4
python -m medqa medbot eval --unseen-only --save    # validation loss on the held-out rows (answer tokens only)
python scripts\plot_training.py                      # loss curves -> docs/figures/
```

Hyperparameters: QLoRA r = 16, α = 16, dropout 0, all attention + MLP projections; AdamW 8-bit, LR 2e-4 cosine with
3 % warm-up, effective batch 8, max length 1 024 tokens, loss on answer tokens only, seed 42.

## Evaluation

```powershell
# held-out test set (150 rows per language), baseline vs fine-tuned
python scripts\run_harness.py --models base medbot_old medbot_full --suite heldout --limit 150 --batch-size 16
# general knowledge: multiple-choice benchmarks
python scripts\run_harness.py --models base medbot_old medbot_full --suite bench --limit 200 --batch-size 8
python scripts\run_harness.py --models base medbot_old medbot_full --suite ru_kk --limit 0 --batch-size 8
# paraphrased questions, RAG, dev-split decoding sweep
python scripts\run_harness.py --models base medbot_full --suite paraphrase --limit 0
python scripts\run_harness.py --models medbot_old --suite dev --limit 50 --tag _dev_len768 --gen-kwargs max_gen_toks=768
# summary tables with paired bootstrap CIs -> results/harness/SUMMARY.md
python scripts\harness_report.py
# error analysis, LLM judge, latency
python scripts\error_analysis.py
python scripts\llm_judge.py validate; python scripts\llm_judge.py test; python scripts\llm_judge.py report
python scripts\measure_latency.py
```

Model names in the runner: `base` (no adapter), `medbot_old` (stage 1, never saw the test rows), `medbot_full`
(= **medbot_new**, stage 2), `saluki`, `lingsante` (GGUF through llama-server; needs `tools/llama_cpp/`).

## Inference

```powershell
python -m medqa medbot chat --lang kk                                    # interactive chat (en / ru / kk)
python -m medqa medbot test --save                                       # 6 smoke-test questions
python -m medqa hopfield ask "What is asthma?" --lang en                 # retrieval-only answer + confidence
```

From Python:

```python
from medqa import medbot
model, tok = medbot.load_model("models/medbot_train_full/lora_adapter")
print(medbot.generate(model, tok, "Демікпенің белгілері қандай?", "kk", temperature=0, max_new_tokens=768))
```

## License and data

MedQuAD is released for research use by its authors (NIH sources). MMedBench and KazMMLU are CC BY-NC and are not
redistributed here. Saluki is CC BY-NC 4.0. A Russian version of this README is in [README_ru.md](README_ru.md).
