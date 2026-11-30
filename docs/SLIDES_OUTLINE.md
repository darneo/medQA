# Slides outline — 10 minutes

Follows the mandatory defense structure (guidelines §2). Times are cumulative targets. Each slide: title, what is
on it, and what to say (speaker notes, ~2–4 sentences). Figures are in `docs/figures/`.

| # | time | slide | on the slide | say |
|---|---|---|---|---|
| 1 | 0:00 | **medQA: trilingual medical QA** | title, names, repo link | "We built a medical question-answering assistant for English, Russian and Kazakh that runs on one 8 GB GPU." |
| 2 | 0:20 | **Problem & task** | input → output example in KK; users; success criteria | "Task: generative QA. Input a health question, output a careful answer in the same language. Success = closer to the NIH reference than the base model on unseen questions, in all three languages, without losing general knowledge." |
| 3 | 1:00 | **Dataset** | MedQuAD 14 368 rows × 3 langs = 43 104; 5 114 diseases; source pie; question-type bar | "MedQuAD answers come from NIH websites; Russian and Kazakh are machine translations. We dropped 85 incomplete rows." |
| 4 | 1:45 | **Splits & leakage** | train 12 931 / held-out 1 437 → clean 1 344; test 450, dev 300; diagram "split by row, then expand to languages" | "We split by row before translating, removed 93 duplicate questions, so no test question or its translation was seen. Dev rows are only for decoding choices." |
| 5 | 2:30 | **Preprocessing & tokenization** | chat template box; BPE example of a Kazakh word; length 1 024; attention mask; loss mask (−100) | "No stemming — the BPE tokenizer handles raw text. Loss only on answer tokens." |
| 6 | 3:00 | **Architecture** | Qwen3-4B decoder block diagram + LoRA side branch (B·A, r 16); 4.0 B frozen, 33 M trainable | "Decoder-only transformer, 36 layers. Base frozen in 4 bit, LoRA adapters on all attention and MLP projections. Why 4B: 27B needs 24 GB to train, we have 8." |
| 7 | 4:15 | **Training** | config table (AdamW 8-bit, LR 2e-4, batch 8, 1 epoch, seed 42); `medbot_old_loss.png`, `medbot_full_training.png` | "Loss 2.17 → 0.58; validation 0.627 close to train → no strong overfitting. Stage 2 trained on the last 10 % for the final model." |
| 8 | 5:15 | **Evaluation protocol** | metrics with definitions: chrF, ROUGE-L, semantic, judge; lm-evaluation-harness; paired bootstrap | "chrF works at character level, good for Kazakh morphology. These metrics measure similarity, not correctness, so we add manual labels and an LLM judge." |
| 9 | 5:45 | **Main result** | table base vs medbot per language; bar chart with CI; "+12.0 chrF [+10.2, +13.9]" | "On 450 unseen questions the adapter adds 12 chrF, every language, CI excludes zero. Also +17 chrF on diseases never seen in training." |
| 10 | 6:30 | **Comparisons & checks** | 27B / 124B ≈ base; RAG; MC benchmarks ≈ unchanged; paraphrases; decoding sweep on dev | "Bigger ready-made models are not closer to the references. Multiple-choice knowledge is roughly unchanged. Best decoding: 768 tokens, chosen on dev, +1.4 on test." |
| 11 | 7:15 | **Error analysis** | hallucination rates (manual + judge); one bad example (template filled with wrong symptoms); `phrasing_vs_meaning.png` | "Medbot hallucinates less than base (33 % vs 47 %) but still too often. Overlap metrics cannot see hallucinations — that is a key limitation." |
| 12 | 8:00 | **Live demo** | terminal: `scripts/demo.py` | follow [DEMO_SCRIPT.md](DEMO_SCRIPT.md) — 1.5 min |
| 13 | 9:30 | **Conclusion** | main result, limitations (MT references, small manual sample, not a medical device), next steps (RAG-aware training, refusal) | "Fine-tuning a small model beat models 30× bigger on this task. Next: train with retrieved context and teach the model to say 'I don't know'." |

## Backup slides (for questions)

- Per-language CI table and per-question-type results (`docs/REPORT.md` §5.2, §5.6).
- Multiple-choice benchmark table (§5.3).
- LLM judge validation: agreement with manual labels, confusion matrix ([LLM_JUDGE.md](LLM_JUDGE.md)).
- Decoding sweep table (§5.6) and repetition examples.
- Hopfield-QA: retrieval-only baseline, why it cannot answer new questions.
- Latency / memory (`results/latency.json`).
