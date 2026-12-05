"""Оценка моделей через lm-evaluation-harness (EleutherAI, pip install "lm-eval[hf]").

    .venv\\Scripts\\python.exe scripts\\run_harness.py                          # medbot_full, MedQuAD en/ru/kk, 50 строк
    .venv\\Scripts\\python.exe scripts\\run_harness.py --models base medbot_old medbot_full --limit 100
    .venv\\Scripts\\python.exe scripts\\run_harness.py --suite bench --limit 200  # стандартные медицинские бенчмарки
    .venv\\Scripts\\python.exe scripts\\run_harness.py --dry-run                  # только показать команды

Наборы задач (--suite):
  medquad — свои задачи harness/tasks/medquad: вопросы датасета на en / ru / kk, ответ генерируется,
            метрики как в ноутбуках (ROUGE-L, chrF, язык, повторы, совет к врачу). Все строки датасета
            были в обучении medbot, так что это проверка воспроизведения, а не обобщения.
  medquad_rag       — то же + справка RAG (3 похожие пары из датасета) в системной подсказке;
                      свой ответ может попасть в справку (вопрос есть в базе знаний).
  medquad_raghidden — то же, но свой ответ из справки убран (как для нового вопроса) — честный вариант.
  heldout[_rag|_raghidden] — то же на ОТЛОЖЕННОЙ выборке: 1344 строки, которых medbot_old не видел при обучении
                      (10 % датасета, seed 42, без дословных повторов вопросов из обучающей части).
                      Главный честный тест: base против medbot_old. medbot_full эти строки видел.
  bench   — готовые англоязычные бенчмарки с выбором варианта ответа (acc): MedQA-USMLE (4 варианта),
            MedMCQA, PubMedQA и медицинские разделы MMLU. Их модели не видели — честное сравнение
            с базовой Qwen3-4B и с цифрами из статей.
  ru_kk   — тесты с выбором ответа на русском и казахском: MMedBench-ru (да/нет), KazMMLU «Медицина» (ru),
            «Биология» (ru, kk). Данные сначала скачать: python scripts/get_benchmarks.py

Модели (--models) запускаются по очереди, чтобы хватило 8 ГБ видеопамяти. Результаты: results/harness/<модель>/.
Saluki и LingSante (GGUF): скрипт сам запускает llama-server (medqa/saluki.py) и оценивает модель через его
OpenAI-совместимый API (--model local-chat-completions); подходят только задачи с генерацией.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "harness" / "tasks"
OUT = ROOT / "results" / "harness"

BASE = "unsloth/Qwen3-4B-unsloth-bnb-4bit"
MODELS = {
    "base": {"pretrained": BASE},
    "medbot_old": {"pretrained": BASE, "peft": "models/medbot_qwen3_4b/lora_adapter"},
    "medbot_full": {"pretrained": BASE, "peft": "models/medbot_train_full/lora_adapter"},
    # medbot_old + ещё эпоха (A) и + перефразы (B), см. scripts/train_more.py; отложенные строки не видели
    "medbot_plus_A": {"pretrained": BASE, "peft": "models/medbot_plus_A/best_adapter"},
    "medbot_plus_B": {"pretrained": BASE, "peft": "models/medbot_plus_B/best_adapter"},
    # C: from A, originals of all 3 languages + checked KK re-translations + RU/KK paraphrases (--data mix)
    "medbot_plus_C": {"pretrained": BASE, "peft": "models/medbot_plus_C/best_adapter"},
    # RAFT: обучен отвечать со справкой RAG v2 (scripts/raft.py); оценивать на heldout_rag2hidden и heldout
    "medbot_raft": {"pretrained": BASE, "peft": "models/medbot_raft/best_adapter"},
    "medbot_dpo": {"pretrained": BASE, "peft": "models/medbot_dpo/best_adapter"},
    "medbot_dpo2": {"pretrained": BASE, "peft": "models/medbot_dpo2/best_adapter"},
    # готовые модели GGUF через llama-server (OpenAI-совместимый API); только задачи с генерацией
    "saluki": {"gguf": "saluki"},
    "lingsante": {"gguf": "lingsante"},
}
SUITES = {
    "medquad": ["medquad_en", "medquad_ru", "medquad_kk"],
    "medquad_rag": ["medquad_rag_en", "medquad_rag_ru", "medquad_rag_kk"],
    "medquad_raghidden": ["medquad_raghidden_en", "medquad_raghidden_ru", "medquad_raghidden_kk"],
    "heldout": ["medquad_heldout_en", "medquad_heldout_ru", "medquad_heldout_kk"],
    "heldout_rag": ["medquad_heldout_rag_en", "medquad_heldout_rag_ru", "medquad_heldout_rag_kk"],
    "heldout_raghidden": ["medquad_heldout_raghidden_en", "medquad_heldout_raghidden_ru",
                          "medquad_heldout_raghidden_kk"],
    # RAG v2 (medqa/rag2.py): настройки через MEDQUAD_RAG2_* (см. harness/tasks/medquad/utils.py), --tag для имени
    "heldout_rag2hidden": ["medquad_heldout_rag2hidden_en", "medquad_heldout_rag2hidden_ru",
                           "medquad_heldout_rag2hidden_kk"],
    "dev": ["medquad_dev_en", "medquad_dev_ru", "medquad_dev_kk"],
    "paraphrase": ["medquad_paraphrase_en", "medquad_paraphrase_ru", "medquad_paraphrase_kk"],
    # pubmedqa убран: в lm-eval 0.4.13 он грузится dataset-скриптом, который datasets 4.x больше не поддерживает
    "bench": ["medqa_4options", "medmcqa", "mmlu_anatomy", "mmlu_clinical_knowledge",
              "mmlu_college_medicine", "mmlu_medical_genetics", "mmlu_professional_medicine"],
    "ru_kk": ["mmedbench_ru", "kazmmlu_medicine_ru", "kazmmlu_biology_ru", "kazmmlu_biology_kk"],
}
GENERATIVE = ("medquad", "medquad_rag", "medquad_raghidden", "heldout", "heldout_rag", "heldout_raghidden", "heldout_rag2hidden",
              "paraphrase", "dev")


def gguf_server(name: str):
    """llama-server для Saluki или LingSante, настроенный на максимум видеокарты.

    Промпт ~150 токенов + ответ до 512, поэтому контекст 2048 вместо 8192: освободившаяся видеопамять уходит под
    слои модели. --fit (по умолчанию включён) сам раскладывает слои / экспертов MoE между GPU и ОЗУ;
    -fitt 256 — оставить 256 МБ свободными вместо 1024, -fitc 1024 — разрешить --fit контекст меньше 4096.
    """
    sys.path.insert(0, str(ROOT))
    from medqa.saluki import SalukiServer, ServerConfig

    fit = ["-fitt", "256", "-fitc", "1024"]
    if name == "lingsante":
        from medqa.config import LINGSANTE_MODEL

        # без --cpu-moe: --fit кладёт на видеокарту столько экспертов MoE, сколько влезает, остальные — в ОЗУ
        config = ServerConfig(model=LINGSANTE_MODEL, port=8081, ctx=2048, parallel=1, extra=fit + ["--no-op-offload"])
    else:
        config = ServerConfig(ctx=2048, parallel=2, extra=fit)
    return SalukiServer(config), config.parallel


def gguf_command(model: str, suite: str, limit: int | None, url: str, parallel: int) -> list[str]:
    if suite not in GENERATIVE:
        raise SystemExit(f"{model}: через API доступны только задачи с генерацией, не {suite}")
    args = {"model": model, "base_url": f"{url}/v1/chat/completions", "num_concurrent": parallel,
            "max_retries": 3, "timeout": 900, "tokenized_requests": False}
    cmd = [sys.executable, "-m", "lm_eval", "run", "--model", "local-chat-completions",
           "--model_args", ",".join(f"{k}={v}" for k, v in args.items()),
           "--tasks", ",".join(SUITES[suite]), "--include_path", str(TASKS_DIR), "--apply_chat_template",
           "--output_path", str(OUT / model), "--seed", "42", "--log_samples"]
    return cmd + (["--limit", str(limit)] if limit else [])


def command(model: str, suite: str, limit: int | None, batch_size: str, device: str,
            num_fewshot: int | None = None, gen_kwargs: str | None = None, tag: str = "") -> list[str]:
    args = {**MODELS[model], "dtype": "bfloat16"}
    if "peft" in args:
        args["tokenizer"] = args["peft"]  # чат-шаблон и токенизатор сохранены вместе с адаптером
    # enable_thinking=False: Qwen3 отвечает сразу, без блока <think> (как в medqa.medbot.chat_text)
    args["enable_thinking"] = "False"
    cmd = [sys.executable, "-m", "lm_eval", "run",
           "--model", "hf", "--model_args", ",".join(f"{k}={v}" for k, v in args.items()),
           "--tasks", ",".join(SUITES[suite]), "--include_path", str(TASKS_DIR),
           "--device", device, "--batch_size", batch_size,
           "--output_path", str(OUT / f"{model}{tag}"), "--seed", "42", "--log_samples"]  # ответы — в samples_*.jsonl
    if suite in GENERATIVE:
        cmd += ["--apply_chat_template"]
    if gen_kwargs:
        cmd += ["--gen_kwargs", gen_kwargs]
    if limit:
        cmd += ["--limit", str(limit)]
    if num_fewshot is not None:
        cmd += ["--num_fewshot", str(num_fewshot)]
    return cmd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", choices=MODELS, default=["medbot_full"])
    p.add_argument("--suite", choices=SUITES, default="medquad")
    p.add_argument("--limit", type=int, default=50, help="строк на задачу (0 — все)")
    p.add_argument("--batch-size", default="1", help="для bench можно auto")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-fewshot", type=int, default=None, help="примеры с ответами в промпте (для bench / ru_kk)")
    p.add_argument("--gen-kwargs", default=None,
                   help="переопределить генерацию, напр. no_repeat_ngram_size=4 или repetition_penalty=1.3")
    p.add_argument("--tag", default="", help="суффикс папки результатов, напр. _norep4 (чтобы не смешивать с обычным прогоном)")
    p.add_argument("--cache", default=None,
                   help="lm-eval --use_cache: sqlite of finished answers, a crashed run resumes from it (results/lm_cache/...)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    for model in a.models:
        if "gguf" in MODELS[model]:
            server, parallel = gguf_server(MODELS[model]["gguf"])
            cmd = gguf_command(model, a.suite, a.limit or None, server.url, parallel)
            print(f"\n=== {model} / {a.suite} ===\n" + subprocess.list2cmdline(cmd), flush=True)
            if not a.dry_run:
                with server:  # запускает llama-server и останавливает его после прогона
                    subprocess.run(cmd, cwd=ROOT, check=True)
            continue
        cmd = command(model, a.suite, a.limit or None, a.batch_size, a.device, a.num_fewshot, a.gen_kwargs, a.tag)
        if a.cache:
            cmd += ["--use_cache", a.cache]
        print(f"\n=== {model} / {a.suite} ===\n" + subprocess.list2cmdline(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
