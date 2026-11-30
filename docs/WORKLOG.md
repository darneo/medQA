# Журнал действий

Каждое действие с проектом записывается сюда (новые записи — сверху внутри дня): время, что сделано, файлы /
коммит, результат. Ведётся с 2026-11-30. Чтение логов и статус-проверки без изменений тоже записываются коротко.

## 2026-11-30

### Сессия 2 (вторая сессия, управляется пользователем напрямую)

- **12:15** — по просьбе пользователя заведён этот журнал (`docs/WORKLOG.md`); дальше каждое действие пишется сюда.
- **12:09** — RAG v2: `medqa/rag2.py` (куски полных ответов, BM25 + bge-m3 через RRF, межъязыковой поиск,
  порог / reranker, свой ответ спрятан во всех языках), задачи harness `medquad_heldout_rag2hidden_*`, suite
  `heldout_rag2hidden` в `scripts/run_harness.py`, `.gitignore` (+`data/rag2_index/`), план `docs/RAG_V2.md`.
  Проверено только на CPU на индексе из 250 строк. Полный индекс и замеры — после обучения (нужна GPU);
  reranker (~2.3 ГБ) не скачан — ждёт согласия. Коммит `54414c7`.
- **11:56** — аудит казахских терминов `scripts/kk_term_audit.py` → `results/kk_term_audit.csv`: 1 051 из 14 368
  строк (7.3 %) с ошибками машинного перевода терминов (термины 420, X-linked → «X-тәрізді» 399, эпонимы 267).
  Датасет не менялся. Коммит `972a0e6`.
- **~11:50** — промежуточный поиск кандидатов транслитерации (скрипты во временной папке, ~300 кандидатов,
  отобраны вручную); один медленный прогон остановлен и переписан.
- **06:19–12:00** — несколько проверок прогресса по логам: обучение `medbot_plus_A` (val loss 0.780 → 0.786 →
  0.786 → 0.781 → 0.776 → 0.771 → 0.767), перефразы (до 29 612 строк), перевод Gemma (до 455 из ~3 000).
  Ничего не менялось.
- **~10:00** — RAG-улучшения поставлены в очередь: память `rag-improvement-queue`, заметка для основной сессии.
- **06:29** — пилот генерации вопросов по тексту (`scripts/grounded_qa.py`, `data/grounded/qa.jsonl`, 4 вопроса
  через Gemma): остановлен пользователем, вопросы оказались о служебном тексте NIH. Коммиты `311838f`, `0ea5713`.
  Правило «всегда коммит + пуш в main после изменений» записано в память.
- **06:10** — проверено, на чём учится этап A: 12 931 обучающая строка (90 %), валидация 600 примеров из 1 194
  отложенных строк, 150 тестовых строк исключены.

### Основная сессия (обучение) — по коммитам

- **06:57** — данные перефраз (KK 12 931, RU 12 931, EN 3 750). Коммит `c14cc45`.
- **06:29** — `scripts/train_more.py` (дообучение с кривой валидации), `scripts/llm_augment.py`
  (перефразы, перевод RU/KK). Коммит `0d71644`. Запущены: обучение `models/medbot_plus_A`, перевод Gemma.
- **03:16–04:00** — правки слайдов (судья, удаление слайдов RAG и казахского анализа, титул).

### Stage A finished (one more epoch over the original training rows, from medbot_old)
- Validation loss on 600 held-out examples (the 150 test rows are excluded): 0.780 at step 0, 0.786 at steps 600–1200, then a steady fall to **0.766** at the end (step 4850, 7 h 09 min). The best checkpoint is the last one.
- Output: `models/medbot_plus_A/best_adapter`. The full curve is in `train_report.json`; model weights are not committed.
- `scripts/train_more.py --data aug` now reads `translations.jsonl` and `translations_checked.jsonl`. It uses only accepted RU/KK translations, and replaces the old `kk_answers_checked.jsonl` logic.
- Gemma translations so far: 588 of 3000. Gemma's API is overloaded, so many requests fail with "too many retries".
