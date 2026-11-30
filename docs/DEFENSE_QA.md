# Defense Q&A cheat sheet

Short, spoken-style answers to the questions in the defense guidelines (§6) and the follow-ups they invite.
Every number is from [REPORT.md](REPORT.md) or a file named there. **Bold** = the sentence to say first.

---

## 1. Task and data

**What is the task? How are inputs and targets represented?**
**Generative question answering for consumer health in English, Russian and Kazakh.** Input: a free-text question
in one language. Target: the MedQuAD reference answer in the same language. Both are rendered with the Qwen3 chat
template (system prompt + user question + assistant answer) and tokenized into BPE token IDs; the model learns to
produce the answer tokens.

**Why this task?** Kazakh and Russian have very few medical resources; a small model that runs on an 8 GB GPU and
answers carefully in the user's language is useful and feasible.

**Where does the data come from? How was it labeled?**
**MedQuAD — 14 368 question–answer pairs written by NIH websites** (GARD, Genetics Home Reference, MedlinePlus …).
The "labels" are the human-written NIH answers. Russian and Kazakh versions are machine translations of both question
and answer. Total 43 104 training examples (rows × 3 languages), 5 114 diseases.

**How was it cleaned?** Dropped rows with an empty question or answer in any language (14 453 → 14 368), stripped
whitespace. No stemming or stop-word removal: the tokenizer works on subwords and raw text keeps the meaning.

**How was it split? How did you prevent leakage?**
**10 % of rows held out with seed 42, split by row before expanding to languages**, so a question's translations
are never on both sides. From the held-out rows I removed 93 whose English question also appears in train
→ 1 344 clean rows; 0 shared answers. Test = 150 rows per language (450 questions); dev = next 100 rows per
language, used only for choosing decoding settings. 90 test questions are about diseases never seen in training.

**Class distribution / imbalance?** It is generation, not classification. The analogue is question type:
"what is" 26 %, symptoms 19 %, treatment 16 %, …; I report results per type (symptoms +29 chrF, causes −1).

## 2. Tokenizer and model

**What does your tokenizer do?**
**Qwen3 byte-level BPE with a 151 k vocabulary.** It splits text into subword pieces and maps them to integer IDs;
Kazakh and Russian words become several pieces. Sequences are truncated to 1 024 tokens; batches are padded with the
EOS token as pad, and the attention mask (1 = real token, 0 = padding) tells attention to ignore the padding.
Labels for prompt tokens are set to −100 so the loss counts only answer tokens.

**Explain the architecture.**
**Qwen3-4B is a decoder-only transformer: 36 layers, each = RMSNorm → grouped-query self-attention with RoPE →
RMSNorm → SwiGLU MLP, with residual connections.** The output goes through the LM head to logits over the vocabulary,
softmax gives next-token probabilities. The base weights are frozen in 4-bit; LoRA adds a trainable low-rank update
B·A (rank 16) to every attention and MLP projection: h = Wx + (α/r)·BAx. 33 M trainable parameters (0.8 %).

**Why this architecture instead of a simpler baseline?**
**The output is free text in three languages — that needs a pretrained generative LM.** A TF-IDF or retrieval
baseline can only return an existing answer (I built one: Hopfield-QA, and it cannot answer new questions — chrF 26
when its own answer is hidden). I chose 4B because the GPU has 8 GB: 4-bit 4B ≈ 3 GB, fine-tuning a 27B needs 24 GB+.

**Why QLoRA, not full fine-tuning?** Full fine-tuning of 4 B parameters in bf16 needs ~60 GB with optimizer states.
QLoRA keeps the base frozen in 4 bit and trains only adapters — fits in 8 GB, adapter is 132 MB, and it limits
forgetting of general knowledge.

**What is the baseline?** **The same Qwen3-4B, same 4-bit weights, same system prompt and decoding, without the
adapter.** So the only difference is the training. Extra comparisons: Saluki 27B, LingSante 124B-MoE, base + RAG.

## 3. Training

**Which loss and optimizer, and why?**
**Next-token cross-entropy on answer tokens only** — the standard loss for language modeling; masking the prompt
stops the model from learning to repeat the question. **AdamW 8-bit** — Adam's adaptive steps work well for
transformers; 8-bit optimizer states save memory. LR 2e-4 with 3 % warm-up and decay (typical for LoRA), effective
batch 8 (2 × 4 gradient accumulation), 1 epoch, seed 42.

**Training time and hardware?** RTX 5060 8 GB, Unsloth + PyTorch 2.11 / CUDA 12.8. Stage 1: 4 850 steps; its wall time was not logged — at the measured stage-2 speed (5.3 s / step) that is ≈ 7 h.
Stage 2: 539 steps, 48 min (`models/medbot_train_full/train_report.json`).

**What do the learning curves show? Over- / underfitting?**
**Train loss falls fast from 2.17 to ~0.9 in the first 300 steps (the model learns format and language), then slowly
to 0.58. Validation loss on held-out rows is 0.627 — close to train, so no strong overfitting.** Overfitting would
show as validation loss rising while train loss keeps falling; underfitting as both staying high. One epoch was
enough; more epochs would risk memorising answers.

**Which checkpoint was selected? How was the test set kept out?**
**No selection: the final step of one epoch.** Nothing was tuned on the test rows. The decoding sweep ran on the dev
rows with a rule fixed in advance; only the winner (768 tokens) was then run once on test.

**What is medbot_new vs medbot_old?** medbot_old = trained on 90 % — used for the honest held-out test. medbot_new =
medbot_old trained further on the remaining 10 % (teacher allowed) — the final deployed model. Its test numbers are
only slightly higher (+0.2…+1.1 chrF), so it did not memorise the answers.

## 4. Metrics and results

**Why these metrics? What do they not measure?**
**chrF = F-score over character 6-grams (β = 2, recall weighted more) — robust to Russian and Kazakh word endings.**
ROUGE-L = F1 of the longest common word subsequence. Semantic similarity = cosine of bge-m3 embeddings (meaning,
not wording). They measure **closeness to the reference, not medical correctness**: a fluent hallucination scores
almost like a correct answer (chrF 36.4 vs 44.2). That is why I added manual annotation and an LLM judge.

**Main result?** **On 450 held-out test questions, medbot beats the base model by +12.0 chrF, 95 % CI
[+10.2, +13.9]**, in every language (EN 34 → 46, RU 28 → 39, KK 18 → 31). With the recommended 768-token setting the
final model is +13.7 [+11.7, +15.7] above base.

**How did you compute the confidence interval?** Paired bootstrap: per-question difference medbot − base on the
same questions, resampled 2 000 times; 2.5 / 97.5 percentiles.

**Does it generalize or memorize?** On 90 test questions about diseases never seen in training, chrF 30.1 → 46.8.
On hand-paraphrased questions it drops ~4 chrF but stays above base (36 vs 30).

**Did fine-tuning hurt general knowledge?** Measured on multiple-choice benchmarks it never saw: MedQA-USMLE 57.5
→ 57.5, small drops (−2…−7) on MedMCQA and RU / KK sets, most within 1–2 standard errors.

**Precision vs recall vs F1?** Precision = share of predicted positives that are correct; recall = share of real
positives found; F1 = their harmonic mean. In my project they appear in chrF (character n-gram precision / recall,
recall weighted ×2) and in the judge validation (hallucination detection precision / recall vs my labels).

**Macro vs micro vs weighted F1?** Macro = average of per-class F1 (each class equal); micro = pooled counts (large
classes dominate); weighted = per-class F1 weighted by class size. My task is generation, so I report per-language
and per-question-type results instead of class-wise F1 — the same idea: aggregates must not hide weak groups
(Kazakh is weakest).

**What does the confusion matrix reveal?** For the judge vs my manual labels: most disagreements are
"partially correct" (mine) vs "hallucination" (judge) — the judge is stricter on small factual errors; it almost
never calls a hallucination correct.

**Are larger models (27B, 124B) better?**
**On similarity to the reference, no — they score like the base model. On correctness, yes.** Three LLM judges agree
that LingSante 124B is correct in 65 % of answers vs 25 % for medbot (score 3.76 vs 2.53 of 5); Saluki 27B 40 %.
They answer correctly in their own words, which chrF punishes. Our contribution is a 4B model that runs on 8 GB at
~10 tokens/s, writes in the right language and style, beats its own base on every measure, and in **Kazakh** matches
the 124B model (judge score 2.55 vs 2.44). Next step: distil the large model's answers into the small one.

**Did RAG help?** It helps the base model (Kazakh chrF 22.7 → 27.3) but hurts medbot (36.1 → 34.0): medbot was never
trained with retrieved context and gets distracted. Fine-tuning alone beats base + RAG.

## 5. Errors and failures

**Give a model failure and how you would investigate it.**
**medbot answers "symptoms of X" for a rare disease with a MedQuAD-style symptom table ("90 % of people have …")
filled with wrong symptoms** — it learned the template, not the facts. Investigate: check whether the disease was
in training (`seen_focus`), retrieve the closest training answers (`python -m medqa rag search`), compare with the
reference, label it with the rubric. Fixes: RAG-aware training, refusing when confidence is low.

**Other failure types?** Repetition loops (mostly Kazakh: base 67 %, medbot 28 % at 768 tokens); misleading names
(mycosis fungoides is a lymphoma, not a fungus); fewer "see a doctor" phrases after fine-tuning in EN / RU.

**How often does it hallucinate?** Manual annotation of 30 test answers per system: base 47 %, medbot 33 %; base
20 % degenerate, medbot 0 %. Three LLM judges on all 450 test questions (majority vote): base 48 % hallucination,
19 % degenerate → medbot_new 39 %, 10 % ([LLM_JUDGE.md](LLM_JUDGE.md)).

**How do you know the LLM judge is reliable?** I validated it on my 60 manual labels: the best judge agrees on 75 % of
labels (Cohen's κ 0.66) and on 92 % for good vs bad; three different judges give the same ranking. It is still an
LLM, not a doctor — I use it to compare systems, not to certify single answers.

## 6. Implementation — where is it?

| question | answer |
|---|---|
| training config | `medqa/medbot.py: TrainOptions`, `train()` |
| prompts / chat template | `medqa/prompts.py`, `medbot.chat_text` |
| data split | `medqa/data.py: unseen_rows`, `harness/tasks/medquad/utils.py: _process` |
| evaluation tasks and metrics | `harness/tasks/medquad/*.yaml`, `utils.py: process_results` |
| runner | `scripts/run_harness.py` |
| results | `results/harness/SUMMARY.md`, `results/harness/<model>/` |
| checkpoint | `models/medbot_train_full/lora_adapter/` (+ `train_report.json`) |
| loss plots | `docs/figures/*.png` |

**Inference latency?** See `results/latency.json` (measured by `scripts/measure_latency.py`): RTX 5060, batch 1, greedy, up to 768 tokens: **medbot_new 10.5 tokens/s, ≈ 42 s per answer (440 tokens), 3.6 GB peak VRAM, 17 s to load**; base 18.9 tokens/s, 3.5 GB. The adapter is applied unmerged (extra LoRA matmuls in every layer); merging it into the weights (`scripts/merge_adapter.py`) removes that overhead.

## 7. Tricky questions

- **"Your references are machine translated — are RU / KK scores valid?"** They measure closeness to an imperfect
  reference; that is why I also use semantic similarity, manual labels and the judge. Absolute values are lower
  for KK partly because of translation noise; the comparison base vs medbot uses the same references, so it is fair.
- **"Is a 4-bit model a fair baseline?"** Yes — the same 4-bit weights are used in both; only the adapter differs.
- **"Why one epoch?"** Validation loss was already close to train loss; more epochs on 39 k examples would start
  memorising answers. Not tuned further because of compute (one epoch ≈ 7 h).
- **"Why not use the test set for everything?"** Choices were made on dev; test was used once per final setting.
- **"Is it safe?"** No — 33 % hallucinations in the manual sample. It is a research prototype, not a medical device.
