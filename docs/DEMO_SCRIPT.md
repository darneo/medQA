# Live demo script (1.5 minutes)

## Before the defense

1. GPU free (close other models); adapter in `models/medbot_train_full/lora_adapter/`.
2. Warm up once, so the model is downloaded and cached (first load ≈ 30–60 s):
   ```powershell
   .venv\Scripts\python.exe scripts\demo.py "What is asthma?" --lang en
   ```
3. Open a terminal at the repo root with a large font. Keep `docs/DEMO_SCRIPT.md` on a second screen.
4. Fallback if the GPU fails: show the saved outputs in `results/harness/per_question_answers.jsonl` /
   `docs/ERROR_ANALYSIS_EXAMPLES.md`.

## During the demo

**1. A Kazakh question not in the dataset wording (30 s)**

```powershell
.venv\Scripts\python.exe scripts\demo.py "Қант диабетінің алғашқы белгілері қандай?" --lang kk --base
```

Say: "Step 1 is the raw question and the Kazakh system prompt. Step 2 is the chat template and the token IDs — the
Kazakh question becomes N subword tokens, attention mask is all ones because there is no padding at batch size 1.
Step 3: medbot's answer, in Kazakh. Step 4: confidence — mean probability of the generated tokens. Below is the base
model on the same prompt: compare language quality and repetition."

**2. A paraphrased English question (30 s)**

```powershell
.venv\Scripts\python.exe scripts\demo.py "What is the best way to treat gout?" --lang en
```

Say: "This wording is not in MedQuAD. The answer follows the NIH style: what it is, treatment options, see a doctor."

**3. Instructor's question (30 s)** — type it in the language they choose:

```powershell
.venv\Scripts\python.exe scripts\demo.py "<instructor question>" --lang ru
```

If the answer is wrong, say so: "This is a hallucination of the kind we measured — 33 % in the manual sample. The
confidence is lower here / the metrics would not catch it, which is why we evaluate with manual labels and a judge."

## What the output shows (mapping to the required pipeline)

| pipeline step | where in the demo output |
|---|---|
| raw text | `1. INPUT` |
| cleaning / normalization, tokenization | `2. PREPROCESSING / TOKENIZATION` (template, token IDs, mask) |
| model input → forward pass → prediction | `3. PREDICTION` |
| confidence / score | `4. CONFIDENCE` (mean token probability, share of tokens with p < 0.5, speed) |
| post-processing | `<think>` removed, 911 → 103 / 112 for RU / KK (`medqa/text.py`) |
