"""Telegram demo bot for medbot_new (Qwen3-4B + QLoRA), running locally on the GPU.

    .venv\\Scripts\\python.exe scripts\\telegram_bot.py

Setup: create a bot with @BotFather in Telegram, put the token into .env (git-ignored):
    TELEGRAM_BOT_TOKEN=123456:ABC...
Optional: TELEGRAM_ALLOWED_USERS=12345,67890 (Telegram user ids; empty = anyone who finds the bot may use it).

Features
  - any message = a health question; the language (EN / RU / KK) is detected from the letters, or set with /lang
  - the answer comes with a confidence line: mean probability of the generated tokens, share of uncertain tokens
    (p < 0.5), number of tokens, time
  - /compare <question> — the same prompt answered by base Qwen3-4B (adapter disabled) and by medbot_new
  - /examples — ready-made questions in three languages; /about — what the model is and how it was evaluated
Generation is greedy, repetition penalty 1.1, max 768 new tokens (the settings chosen on the dev split).
One GPU: questions are answered one at a time (a lock); others wait in line.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from telegram import Update  # noqa: E402
from telegram.constants import ChatAction  # noqa: E402
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters  # noqa: E402

ADAPTER = ROOT / "models" / "medbot_train_full" / "lora_adapter"
MAX_NEW_TOKENS = 768
LANG_NAME = {"en": "English", "ru": "Русский", "kk": "Қазақша"}
DISCLAIMER = {
    "en": "⚕️ Research prototype, not medical advice. Emergency: 112.",
    "ru": "⚕️ Исследовательский прототип, не медицинская консультация. Экстренно: 103 / 112.",
    "kk": "⚕️ Зерттеу прототипі, медициналық кеңес емес. Жедел жәрдем: 103 / 112.",
}
# checked on the GPU before the demo: these get good answers (common diseases such as asthma or glaucoma do NOT
# always — e.g. "Демікпе дегеніміз не?" is answered as a speech disorder; a known failure to show honestly)
EXAMPLES = [
    ("kk", "Үлкен артериялардың транспозициясы дегеніміз не?"),
    ("kk", "Қант диабеті дегеніміз не?"),
    ("kk", "Котс плюс синдромы қанша адам зардап шегеді?"),
    ("ru", "Каковы симптомы гипертонии?"),
    ("ru", "Сколько людей страдает синдромом Коутса плюс?"),
    ("en", "Is cystic fibrosis inherited?"),
]
ABOUT = (
    "<b>medbot_new</b> — Qwen3-4B (4-bit) fine-tuned with QLoRA (33 M trainable parameters, 0.8 %) on MedQuAD "
    "(NIH) in English, Russian and Kazakh: 14 368 questions × 3 languages.\n\n"
    "<b>Evaluation</b> (450 held-out test questions, lm-evaluation-harness): chrF +12.0 vs the base model "
    "[95 % CI +10.2, +13.9]; hallucinations 48 % → 39 %, broken answers 19 % → 10 % (3 blind LLM judges).\n\n"
    "<b>Limits</b>: still hallucinates (genes, statistics of rare diseases); not a medical device.\n\n"
    "Runs locally on an RTX 5060 8 GB, ~10 tokens/s. Code: github.com/darneo/medQA"
)

log = logging.getLogger("medbot")
STATE: dict = {}  # model, tokenizer, lock


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def allowed(update: Update) -> bool:
    ids = {s.strip() for s in os.environ.get("TELEGRAM_ALLOWED_USERS", "").split(",") if s.strip()}
    return not ids or str(update.effective_user.id) in ids


def generate(question: str, lang: str, base: bool = False) -> dict:
    """Blocking generation (runs in a worker thread). base=True disables the LoRA adapter."""
    from demo import LAST_LOOP_CUT, run  # scripts/demo.py: greedy decoding + token probabilities + loop stop

    from medqa import medbot
    from medqa.prompts import build_messages

    model, tok = STATE["model"], STATE["tok"]
    prompt = medbot.chat_text(tok, build_messages(question, lang), add_generation_prompt=True)
    if base:
        with model.disable_adapter():
            text, conf, low, n, dt = run(model, tok, prompt, lang, MAX_NEW_TOKENS)
    else:
        text, conf, low, n, dt = run(model, tok, prompt, lang, MAX_NEW_TOKENS)
    fixed = []
    if not base:  # medqa/names.py: rare names garbled by the model -> spelling from the question
        from medqa.names import fix_names

        text, fixed = fix_names(question, text, lang)
    return {"text": text.strip() or "…", "conf": conf, "low": low, "n": n, "dt": dt, "loop": LAST_LOOP_CUT["value"],
            "fixed": fixed}


LOOP_NOTE = {"en": "🔁 a repetition loop was detected and cut", "ru": "🔁 обнаружен и обрезан повтор",
             "kk": "🔁 қайталану анықталып, қысқартылды"}


def footer(r: dict, lang: str, name: str) -> str:
    loop = f"\n{LOOP_NOTE[lang]}" if r.get("loop") else ""
    if r.get("fixed"):  # names corrected by medqa/names.py
        loop += "\n✏️ " + ", ".join(f"{escape(a)} → {escape(b)}" for a, b in dict(r["fixed"]).items())
    return (f"\n\n— <i>{name} · {LANG_NAME[lang]} · confidence {r['conf']:.2f} · uncertain tokens {r['low']:.0%} · "
            f"{r['n']} tokens in {r['dt']:.0f} s</i>{loop}\n{DISCLAIMER[lang]}")


def escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


async def send_long(update: Update, text: str) -> None:
    """Telegram allows 4096 characters per message."""
    while text:
        cut = text if len(text) <= 4000 else text[: text.rfind("\n", 0, 4000) if "\n" in text[:4000] else 4000]
        await update.effective_message.reply_text(cut, parse_mode="HTML", disable_web_page_preview=True)
        text = text[len(cut):].lstrip()


async def keep_typing(update: Update, stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            await update.effective_chat.send_action(ChatAction.TYPING)
        except Exception:  # noqa: BLE001
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=4)
        except asyncio.TimeoutError:
            pass


async def answer(update: Update, context: ContextTypes.DEFAULT_TYPE, question: str, compare: bool = False) -> None:
    if not allowed(update):
        await update.effective_message.reply_text("Sorry, this demo bot is private.")
        return
    from medqa.text import detect_language

    lang = context.chat_data.get("lang") or detect_language(question)
    if STATE["lock"].locked():
        await update.effective_message.reply_text("⏳ The GPU is busy with another question, yours is next…")
    stop = asyncio.Event()
    typing = asyncio.create_task(keep_typing(update, stop))
    try:
        async with STATE["lock"]:
            runs = [("base Qwen3-4B (no fine-tuning)", True), ("medbot_new (fine-tuned)", False)] if compare \
                else [("medbot_new", False)]
            for name, base in runs:
                r = await asyncio.to_thread(generate, question, lang, base)
                log.info("%s | %s | %d tok %.1fs conf %.2f", lang, name, r["n"], r["dt"], r["conf"])
                head = f"<b>{escape(name)}</b>\n" if compare else ""
                await send_long(update, head + escape(r["text"]) + footer(r, lang, name))
    except Exception as e:  # noqa: BLE001
        log.exception("generation failed")
        await update.effective_message.reply_text(f"Error: {e}")
    finally:
        stop.set()
        await typing


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await answer(update, context, update.effective_message.text)


async def on_compare(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = " ".join(context.args)
    if not q:
        await update.effective_message.reply_text("Usage: /compare Демікпенің белгілері қандай?")
        return
    await answer(update, context, q, compare=True)


async def on_lang(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    arg = (context.args or [""])[0].lower()
    if arg in LANG_NAME:
        context.chat_data["lang"] = arg
        await update.effective_message.reply_text(f"Answer language: {LANG_NAME[arg]}")
    else:
        context.chat_data.pop("lang", None)
        await update.effective_message.reply_text("Language: automatic (from the question). Use /lang en | ru | kk to fix it.")


async def on_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "👋 <b>medQA bot</b> — medical questions in English, Русский, Қазақша.\n\n"
        "Just send a question, e.g. <i>Демікпенің белгілері қандай?</i>\n\n"
        "/compare &lt;question&gt; — base model vs fine-tuned model\n"
        "/examples — sample questions\n/lang en|ru|kk — fix the answer language\n/about — model and evaluation\n\n"
        + DISCLAIMER["en"], parse_mode="HTML")


async def on_examples(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    lines = [f"{LANG_NAME[l]}: <code>{escape(q)}</code>" for l, q in EXAMPLES]
    await update.effective_message.reply_text("Tap to copy, then send:\n\n" + "\n".join(lines), parse_mode="HTML")


async def on_about(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(ABOUT, parse_mode="HTML", disable_web_page_preview=True)


def main() -> None:
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_env()
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("Put TELEGRAM_BOT_TOKEN=... into .env (create the bot with @BotFather).")

    from medqa import medbot

    log.info("loading %s …", ADAPTER)
    STATE["model"], STATE["tok"] = medbot.load_model(ADAPTER)
    STATE["lock"] = asyncio.Lock()
    log.info("model ready")

    app = Application.builder().token(token).concurrent_updates(True).build()
    app.add_handler(CommandHandler(["start", "help"], on_start))
    app.add_handler(CommandHandler("compare", on_compare))
    app.add_handler(CommandHandler("lang", on_lang))
    app.add_handler(CommandHandler("examples", on_examples))
    app.add_handler(CommandHandler("about", on_about))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
