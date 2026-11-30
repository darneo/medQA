# Live demo script (1.5 minutes)

## Option A: Telegram bot (the instructor can type questions on their own phone)

1. Create a bot with @BotFather and put `TELEGRAM_BOT_TOKEN=...` into `.env` (git-ignored).
2. On the GPU computer, run `.venv\Scripts\python.exe scripts\telegram_bot.py`. The model takes about 20 s to load,
   then the bot answers. Each answer takes 10–80 s.
3. Commands:
   - a plain message is answered by medbot_new; the language is detected automatically;
   - `/compare <question>` answers with the base model and medbot_new;
   - `/examples` lists questions that were checked to work;
   - `/lang en|ru|kk` fixes the answer language;
   - `/about` shows the model and the evaluation numbers.
4. Each answer ends with a confidence line (mean token probability, share of uncertain tokens, speed) and a
   disclaimer.
5. Known failure, worth showing honestly: «Демікпе дегеніміз не?» (asthma) is answered as a speech disorder, and
   «Что такое глаукома?» names the lens instead of the optic nerve. These are common diseases whose machine-translated
   names in MedQuAD differ from everyday words.

## Option B: terminal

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
