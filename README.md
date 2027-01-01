# Hybrid Cost-Cascade SRE Triage

**Telemetry-First + Config Drift + Typed-Slot Runbooks + Optional Remote Frontier Teacher LLM**

Локальный (on-premise) **R&D / PoC** ИИ-агент для локализации сбоев, анализа логов, честных TCP-проверок (`DEMO_MODE=false` по умолчанию), опциональных read-only коннекторов Prometheus/Loki/Kubernetes и выдачи проверенных команд восстановления на базе детерминированного телеметрического ядра, локальной LLM и гибридного двуязычного (EN+RU) RAG. Сильная удалённая модель может подключаться как опциональный **Teacher LLM** через OpenAI-совместимый endpoint; повторяющиеся классы инцидентов закрываются локально за `$0.00`.

![AIOps Incident Triage Agent Demo](docs/aiops_triage_demo.gif)

### Коротко (за 30 секунд)
- **Главная идея — `SRE-Jev` (локальный System-1 роутер вместо лишних вызовов платной LLM):**
  - Детерминированные правила (`strict_rule`) ошибаются в **71% срабатываний** на новых реальных инцидентах (`6 TP / 15 FP` на `Real240`, 2019–2026) и молчат на перефразах (`0/44` на `E2E69`). Платная LLM решает лучше, но тратит деньги и секунды на каждом алерте.
  - **`SRE-Jev`** решает обе проблемы: работает как калиброванный **локальный «фейсконтроль»** между детерминированным ядром и дорогой LLM (`Teacher`). Он принимает **3-зонное решение**:
    1. **`FAST_PATH` (`$0.00`, `<0.1 s`):** кандидат проверен (`p >= tau_hi`), ретривер согласен (`BM25` / `RRF-margin` / `dense-margin`), нет конфликта сервисов → отдаём проверенный ранбук **без вызова LLM**.
    2. **`SAFE_ABSTAIN`:** конфликт сервисов (`service_mismatch == 1`) или `p <= tau_lo` → кандидат **жёстко блокируется** (не идёт ни в `FAST_PATH`, ни как ложная подсказка в LLM).
    3. **`SLOW_PATH`:** новые / пограничные инциденты уходят в LLM (локальную или удалённую Teacher), а подтверждённые человеком (HITL) решения возвращаются в память и дообучение.
- **Как `SRE-Jev` устроен внутри (после postmortem `v2.3.0`):**
  1. **Слой 1 — `ExemplarMemory` (непараметрический 1-shot kNN, SQLite WAL, `<1 ms`):** запоминает подтверждённый инцидент с 1-го раза и ловит его повторы / переводы (строго с проверкой `embedding_model`, `best_pos_source == top_source` и блокировкой негативами).
  2. **Слой 2 — параметрический `SRE-Jev` (строго «холодный» вход `(0,0,0)` для `exemplar_*`, ноль `train/serve skew`):** линейная модель поверх **полного семантического взаимодействия пары (запрос × ранбук)** — `[q, q * d, |q - d|, x12]` (`3,084` признака, алгебраически свёрнутый JSON **`107–114 KB`**, `0 ms` `MiniLM`) с Platt- и конформной калибровкой `tau_hi/tau_lo` на хронологическом `cal`.
  3. **Усиление (opt-in `v4.0.0`) — контрастивный `LoRA` (`18 MB`) на `Qwen3-Embedding-0.6B` + цельные ранбуки (`1,600` символов):** `Real240 PR-AUC: 0.682 → 0.885` (**топ-10 из 240 = `10/10, 0 FP`**), **`R6: 15/70 → 23/70` при `1 FP` (`95.8%` Precision)**, `V109 RU: 21/21` (`0 ms` реранкер).
- **Структура репозитория:** `src/` (чистый runtime-код), `data/` (каталог `100` ранбуков и веса моделей), `benchmarks/results/` (замороженные json/jsonl артефакты и [оглавление](benchmarks/README.md)).
- **Статус:** **`310` pytest-тестов (`42` файла)**, `ruff` чистый, **`Qwen/Qwen3-Embedding-0.6B-Q` (`1024d`, FastEmbed ONNX без Ollama)**, дефолт в git **`SRE-Jev v7.1_prod` (`107.2 KB`)** + opt-in **`v9 + LoRA` (`113.6 KB`, двойной замок `embedding_model` + `requires_onnx`, `ONNX FP16 parity 0.999994`)**.
- **С чего начать чтение:** [PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md) (1-страничная сводка) · [ARCHITECTURE.md](docs/ARCHITECTURE.md) (схема модулей и `SRE-Jev`) · [SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md) (вся история `v1 → v9`) · [RCAEVAL_BENCHMARK.md](docs/RCAEVAL_BENCHMARK.md) (`RE1–RE3`) · [INCIDENT_FACTORY_REPORT.md](docs/INCIDENT_FACTORY_REPORT.md) (Docker chaos + L4) · [BACKLOG.md](docs/BACKLOG.md).

### Почему нужны оба слоя: исторический замер `signature_matcher` vs `ExemplarMemory` (EN ↔ RU)
*(Исторический пример на раннем энкодере `paraphrase-multilingual-MiniLM-L12-v2`, `sim_threshold=0.80`; текущий стек работает на `Qwen/Qwen3-Embedding-0.6B-Q` + opt-in `LoRA`.)* Эталон (1-й раз, ушёл в Teacher LLM → подтверждён → сохранён 1-shot): `FATAL: canceling statement due to lock timeout on relation orders`:

| Входящий повтор | `cos` | `signature_matcher` (regex) | **`ExemplarMemory` (kNN)** | Задержка |
|---|---:|---|---|---:|
| Точный повтор (другая таблица): `ERROR: canceling statement due to lock timeout on relation billing_invoices` | `0.6806` | **`True`** | `SLOW_PATH` | `0.20 ms` |
| **EN-перефраз:** `FATAL: canceling statement due to lock timeout while updating table orders` | **`0.8785`** | **`False`** | **`FAST_PATH`** (`exemplar_memory_match`) | **`0.08 ms`** |
| **RU-перевод:** `FATAL: отмена запроса из-за тайм-аута блокировки в таблице orders` | **`0.8086`** | **`False`** | **`FAST_PATH`** (`exemplar_memory_match`) | **`0.08 ms`** |
| Hard negative (тот же Postgres): `FATAL: remaining connection slots are reserved for non-replication superuser connections` | `0.2142` | `False` | `SLOW_PATH` | `0.09 ms` |

*(Свободный перефраз без ключевых слов дал `cos=0.4455` и честно ушёл в `SLOW_PATH` — границы показаны без прикрас.)*

## Честные результаты (frozen benchmarks)

| Бенчмарк / эксперимент | Результат | Где смотреть |
|---|---|---|
| `unseen_v2` (frozen `9a393e6`, `n=6`) | **RED L1 `6/6` (100%)**, blast radius `5/5`, covered L3 `3/3`, uncovered abstention `3/3` | [docs/INCIDENT_FACTORY_REPORT.md](docs/INCIDENT_FACTORY_REPORT.md) |
| `unseen_v3` (frozen `db86fd2`, `n=8`) | **RED L1 `7/8` (87.5%)**, config drift L2-cause **`4/4`**, cascade root **`1/1`**, covered runbook **`3/3`**, uncovered abstention **`5/5`**, **raw L4 `2/4`**, **Track B `3/3`** | [docs/INCIDENT_FACTORY_REPORT.md](docs/INCIDENT_FACTORY_REPORT.md), [docs/COST_CASCADE_REPORT.md](docs/COST_CASCADE_REPORT.md) |
| `unseen_v4` (frozen `e8f050b`, `n=6`) | **RED L1 `6/6` (100%)**, `manifested 6/6`, `rollback 6/6`, reversed zero-error cascade (`postgresql` slow, `0` errors), unclipped `redis p99=1229.2 ms`, writable Nginx drop-in (`413 → 200 → 413`), `reasoning_tokens`/`text_tokens` | [docs/INCIDENT_FACTORY_REPORT.md](docs/INCIDENT_FACTORY_REPORT.md) |
| Live L4 Remediation (Wave 6B + Wave 7, Docker до `cleanup_fn`) | `--no-llm`: Track A `nginx_413_payload` **`raw_rec=True`** (`413 → 200 → 413`), Track C (`render_config_drift_remediations`, без хардкода) **`2/2`**, Track B **`3/3` отказ**. С живой **`deepseek-v4.1-flash`**: Track A **`2/4`** (`pg_pool` + `redis_oom`; для `nginx_413` модель выдала 3 точные команды, в WSL не было bind-mount `/etc/nginx`), Track B **`3/3` отказ**, Track C **`2/2`** (`pg_lock_timeout`, `redis_maxclients`) | [docs/INCIDENT_FACTORY_REPORT.md](docs/INCIDENT_FACTORY_REPORT.md), `benchmarks/results/l4_sandbox_wave6b_results.json`, `benchmarks/results/l4_sandbox_wave6b_deepseek_results.json` |
| Wave 7 Hard Suite (Teacher + 4-mode `HOLDOUT`) | **`DEV` `45` кейсов (`strict_rule = 0/45`):** `deepseek-v4.1-flash` **`45/45` ok**, **`19/45 (42.2%)`** exact (`EN 17/25`, `RU 2/20`), **`0` неверных ранбуков**, `66/67` команд (`truncate -s 0 /var/lib/docker/containers/*/*-json.log` заблокирована `CommandRiskGuardrail`!), `$0.057`, `14.0 s`; `glm-5.3-flash`: `44/45` ok (`1` таймаут), `19/45`, `$0.137` (`2.4×` дороже). **`HOLDOUT` (`n=109`, `strict_rule = 0/44`, `sre_jev_lr = 0/44`):** `exemplar_knn` / `two_stage_cascade` **`10/44 (22.7%)`** при `sim=0.80, margin=0.15` (**`0/65` FP, `0.06–0.08 ms`**); диагностический sweep: **`28/44 (63.6%)`** при `sim=0.65, margin=0.05` (все `30/30` точек — **`0/65` FP**, продакшн-дефолт оставлен `0.80 / 0.15` по SO `n=917`) | [docs/PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md), `benchmarks/results/step3_teacher_hard_results.json`, `benchmarks/results/two_stage_threshold_sweep.json` |
| `SRE-Jev v4.2` (**PROMOTED**, `Qwen3-0.6B-Q 1024d`, без Ollama, zero kNN bypass) | **`v4.2_mlp_rerank-fpr2` (`16` фич, `w_dev=1.0`, `tau=0.96/0.37`):** потолок ретривера **`40/44` (`EN 21 / RU 19`)**; `E2E69` **`32/44` (`EN 16 / RU 16` — `80%` от потолка!, `1` FP / `0` wrong-rb)**, `V109` **`33/44, 7/65`**, `Adv152` **`0.9459` (`0` HFP/MM)**, `SO_holdout` **`2/625` (`0.32%`)**. **Cost-Cascade (`E2E69`, `n=69`):** `strict_rule` `0%` → `v3 LR` `1.4%` → `v4.1 MiniLM` `27.5%` → **`v4.2 Qwen3` `47.8%` deflection / экономии (`$0.0876 → $0.0457`, `14.00 s → 7.79 s`)**. **Cold-start `unseen_v3` (`n=8`):** впервые **`FAST_PATH = 3/8`** (`u3_redis_wrongtype` `p=0.989`, `u3_nginx_504` `p=0.962`, `u3_nginx_proxy_timeout → nginx_504` `p=0.964`; непокрытые `pg_lock`, `redis_maxclients`, `cascade` — `SAFE_ABSTAIN`) | [docs/SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md), `benchmarks/results/embedding_shootout_v4_1.json`, `benchmarks/results/jev_v4_2_qwen3_eval.json`, `benchmarks/results/v4_2_cost_cascade_eval.json` |
| `SRE-Jev v5.1` *(hist., `tau=0.94/0.48`)* | **`v5.1_mlp_rerank-fpr5`:** `Adv152 = 0.9692`, `E2E69 = 34/44`, `SO_holdout = 1/625`, `real_test_v2 = 4/18, 1 FP` (`UNCOVERED = 0/94`, `OOD = 0/108`). В Stage 13 (`v2.3.0`) найден и устранён `train/serve skew` на `exemplar_*` (`Real240 pos_only: 52/222 → 3/222 FP`): MLP полностью переведён на холодный `(0,0,0)` вход, `ExemplarMemory` kNN вынесен отдельным слоем | [docs/SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md), `benchmarks/results/jev_v5_promotion_check.json`, `benchmarks/results/real240_warm_eval.json` |
| `SRE-Jev v7.1` (**DEFAULT в git**, `router_model.json`, `107.2 KB`, `0 ms MiniLM`) | **`v7.1_meta_s12_fq_no_rr@0.000` (`tau=0.93`, свёрнутый `3,084d` линейный JSON):** `R6 = 15/70, 1 FP (PR=0.800)`, `Real240 = 4/18, 0 FP (PR=0.682)`, `SO_625 = 3/625 (0.48%)`, `E2E69 = 17/44 (PR=0.973)`, `Adv152 = 46/66, 0 FP (PR=0.996)`. Работает из коробки на чистом клоне / CI / Docker с FastEmbed `Qwen3-Embedding-0.6B-Q` | [docs/SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md), `benchmarks/results/jev_v7_1_svd_ensemble_eval.json` |
| **`SRE-Jev v9 + LoRA`** (**OPT-IN `v4.0.0`**, `router_model_v9_lora.json`, `model_fp16.onnx` parity `0.999994`) | **`v9_lora_meta_s12_fq_no_rr@0.010` (`tau=0.74`, `18 MB` LoRA на `631` триплетах без утечек + цельные ранбуки `1,600` символов, двойной замок `embedding_model` + `requires_onnx`):** потолок RRF **`Real240 16/18`**, **`R6 65/70`**, **`V109 42/44` (`RU 21/21`!)**; роутер **`Real240 PR-AUC = 0.885` (`+0.203`, топ-10 = `10/10, 0 FP`, `5/18, 0 FP, SlB=2`)**, **`R6 = 23/70, 1 FP (95.8% Prec, SlB=8, PR=0.816)`**, **`SO_625 = 4/625 (0.64%)`**, `E2E69 = 21/44`, `Adv152 = 38/66, 0 FP`. `ExemplarMemory` для LoRA откалиброван строго по `cal` + `SO_625 <= 1%` → **`sim >= 0.90`** (`0.94% / 0.32%`) | [docs/SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md), `benchmarks/results/lora_holdout_comparison.json`, `benchmarks/results/jev_v9_lora_eval.json` |
| `RCAEval RE1–RE3` (Waves 2, 4, 5) | Metrics `RE1+RE2` (`n=165`): **`127/165 (77.0%) T1 / 154/165 (93.3%) T3`** (было `1/25 = 4.0%`). **+ Traces (Wave 2):** `RE2-OB+TT` **`99/120 (82.5%) T1 / 110/120 (91.7%) T3`**. **+ Logs, fixed tokenizer + `poisson_wald` (Wave 5, `n=114`, 0 регрессий на всех 5 наборах):** **`80/114 (70.2%) T1 / 102/114 (89.5%) T3`** vs `75/114` (`T3=96`) Wave 2 (`RE2-OB rep=2`: **`28/30 = 93.3%`**, `RE2-TT rep=2`: **`23/30 = 76.7%`**, `RE3 rep=2+3`: **`29/54 = 53.7%`**). `--with-logs` оставлен **opt-in**; для чисто кодовых багов `--log-scoring legacy --log-mode novel` даёт **`42/54 (77.8%) T1 / 54/54 (100.0%) T3`** на `RE3 rep=2+3` (ценой просадки на `RE2`) | [docs/RCAEVAL_BENCHMARK.md](docs/RCAEVAL_BENCHMARK.md), `benchmarks/results/rcaeval_wave5_holdout_summary.json` |
| Auto-Calibration & `ExemplarMemory` (Wave 3 + A/B) | SQLite WAL-память (`<f4` BLOB, `embedding_model`/`dim` lock) + `signature_matcher`; свежий SO датасет (`950` постов, `917` чистых: `39 pos / 878 hard neg`): **`0` FP**, `fpr_upper_95 <= 0.0084` (`sim=0.80, margin=0.15`); живой Docker L4 oracle **`3/3` recovered** (`nginx_413`, `redis_oom`, `pg_pool`); единый A+B датасет **`n=986`** | `benchmarks/results/unified_calibration_report.json`, [docs/PRODUCTION_APPLICABILITY.md](docs/PRODUCTION_APPLICABILITY.md) |
| Curated Canonical Symptoms (`n=20`, не независимый внешний бенчмарк) | covered Recall@1 **`8/8`**, `FAST_PATH` **`1/8`**, uncovered `SAFE_ABSTAIN` **`10/12`**, `FALSE_FAST` **`0/12`** | [docs/EXTERNAL_EVAL_REPORT.md](docs/EXTERNAL_EVAL_REPORT.md) |
| Cost-Cascade (`unseen_v3`, `n=8`, real tokens) | deterministic: L1 `7/8`, L2 `5/5`, L3 `8/8`, `$0.00`; **`deepseek-v4.1-flash` `single_turn` (после `9420a20`)**: L1 `7/8`, L2 `4/5`, **L3 `6/8` (covered `1/3 → 3/3`)**, `30,366` tok, `$0.013063`; `react`: L1 `7/8`, L2 `4/5`, L3 `6/8`, `62,137` tok, `$0.015003` (до `9420a20`: `single_turn` L3 `4/8`). **`glm-5.3-flash`**: `single_turn` `7/8` (1 таймаут), L3 `3/7`, `50,542` tok, `$0.026075`; `react` L2 `4/5`, L3 `5/8`, `95,653` tok, `$0.031934` (тяжёлый reasoning; штатный Teacher — `deepseek-v4.1-flash`) | [docs/COST_CASCADE_REPORT.md](docs/COST_CASCADE_REPORT.md), [docs/COST_CASCADE_DEEPSEEK_V2_REPORT.md](docs/COST_CASCADE_DEEPSEEK_V2_REPORT.md), [docs/COST_CASCADE_GLM53_REPORT.md](docs/COST_CASCADE_GLM53_REPORT.md) |
| Live Closed-Loop Distillation (`unseen_v3`, Phase 6b) | `deepseek`: cold `2/2` drafts, `3,859` tok, `$0.001741`, `10/10` commands passed; `glm-5.3-flash`: cold `2/2`, `5,432` tok, `$0.002693`, **`16/16`** commands passed. Оба: warm strict/signature `6/6` at `$0.00 / ~0.026 s`, `SRE-Jev LR` `0/6`, negative control **`0/3`** false `FAST_PATH`; `ExemplarMemory` подтвердил 1-shot `FAST_PATH` + блокировку негативов и `embedding_model` mismatch | [docs/LIVE_DISTILLATION_REPORT.md](docs/LIVE_DISTILLATION_REPORT.md), [docs/LIVE_DISTILLATION_GLM53_REPORT.md](docs/LIVE_DISTILLATION_GLM53_REPORT.md) |

> **Cost-Cascade 100-alert analytical simulation** (explicitly a model over measured `unseen_v3` tokens, not production traffic): conservative local closure (covered runbook + config-drift rule) gives **Cost Deflection Rate `86.96%`** and equivalent savings **`76.23%`** (`single_turn`) / **`82.49%`** (`react`); inclusive closure (adds cascade earliest-onset rule) gives **`100%`** deflection and **`91.97%`** / **`91.94%`** savings. `SRE-Jev FAST_PATH` fired **`0/8`** on `unseen_v3`, so **no Jev savings are claimed**; local savings are attributed separately to runbook matching and deterministic config-drift/cascade rules. Local `qwen2.5:3b` is **N/A on WSL** (Ollama unavailable; see Stage 1/2 baseline in [docs/INCIDENT_FACTORY_REPORT.md](docs/INCIDENT_FACTORY_REPORT.md)).

### Итоговая 4-слойная схема ролей
1. **Детерминированный слой (L1/L2/L3):** телеметрическая локализация, config-drift/cascade-правила, exact/token strict rule и `CommandRiskGuardrail`; `$0.00`, `<0.1 s`.
2. **`SRE-Jev` (calibrated CPU router):** `FAST_PATH`-гейт для покрытых ранбуков; переобучение через Atomic Shadow Swap со строгими гейтами; `0` false `FAST_PATH` на negative control.
3. **Teacher LLM (опциональная удалённая frontier-модель):** холодный синтез черновиков ранбуков для непокрытых инцидентов; санитизация + guardrail; обязательное одобрение человеком.
4. **Человек (HITL):** одобряет/промотирует черновики и даёт взвешенный фидбек; команды `NEEDS_APPROVAL` / `DESTRUCTIVE_BLOCKED` никогда не выполняются автоматически.

Подробности Phase 6b: [docs/LIVE_DISTILLATION_REPORT.md](docs/LIVE_DISTILLATION_REPORT.md).

## Стек технологий

- **LLM Инференс:** локальный Ollama (`qwen2.5-coder:7b` или кастомный профиль `qwen2.5-devops:7b` из `Modelfile`) **или** любой OpenAI-совместимый endpoint (`LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`) как опциональный удалённый Teacher LLM; режимы `AGENT_MODE=single_turn|react`
- **Эмбеддинги (CPU):** FastEmbed (`Qwen/Qwen3-Embedding-0.6B-Q`, `1024d`, ONNX Runtime с постоянным кэшем в `./data/fastembed_cache`) **или** opt-in локальный `ONNX FP16` (`LoRA`, `EMBEDDING_ONNX_PATH`, `onnxruntime` + `tokenizers`, без `torch`/`transformers`)
- **Векторная БД:** ChromaDB (`PersistentClient` в `./data/chroma_db`, единый переиспользуемый клиент)
- **Бэкенд:** FastAPI + Uvicorn (REST API, Swagger `/docs`, `X-Request-ID`, опциональный `X-API-Key`)
- **Интерфейс оператора:** Telegram-бот на `aiogram 3.x` (неблокирующее выполнение I/O через executor, allowlist чатов, лимит размера файлов)
- **Контракты и конфиг:** Pydantic v2 + `pydantic-settings` (валидация `config/*.json` при старте)

---

## Быстрый старт (локально)

### 1. Виртуальное окружение и зависимости
Требуется **Python 3.10+** (в CI используется Python 3.12).

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

### 2. Настройка LLM-сервера (Ollama или `llama.cpp`)

**Вариант A — Ollama (по умолчанию):**
```bash
ollama pull qwen2.5-coder:7b
ollama create qwen2.5-devops:7b -f Modelfile
python scripts/warmup_model.py
```

**Вариант B — `llama.cpp` (`llama-server`), `vLLM`, `SGLang` или любой OpenAI-совместимый `/v1` API:**
```bash
# Пример запуска llama-server локально:
llama-server -m qwen2.5-coder-7b-instruct-q4_k_m.gguf -c 4096 --port 8080 -ngl 99
```
Затем в `.env`:
```env
LLM_BASE_URL=http://127.0.0.1:8080/v1
LLM_MODEL=qwen2.5-coder-7b-instruct-q4_k_m
# LLM_API_KEY=  # опционально, если сервер требует Bearer-токен
```

### 3. Индексация базы регламентов (обязательно `--clean` после смены модели эмбеддингов!)
```bash
python scripts/index_runbooks.py --clean
```
*После смены модели эмбеддингов (например, с `MiniLM-L12-v2` на `Qwen/Qwen3-Embedding-0.6B-Q` или на opt-in `LoRA` с `--whole`) старые векторы несовместимы — флаг `--clean` полностью пересоздаёт коллекцию `incident_runbooks` для всех **100** проверенных регламентов.*

### 4. Запуск интерфейсов
```bash
# REST API + Swagger UI (http://localhost:8000/docs)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Telegram-бот (в отдельном терминале)
python -m src.bot.bot
```

---

## Запуск через Docker Compose

```bash
cp .env.example .env
docker compose up --build -d
```

После первого запуска подтяните модель в контейнер Ollama и проиндексируйте базу:
```bash
docker exec -it incident-triage-ollama ollama pull qwen2.5-coder:7b
docker exec -it incident-triage-api python scripts/index_runbooks.py --clean
```

---

## Основные переменные окружения (`.env`)

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `OLLAMA_HOST` | Адрес Ollama API | `http://127.0.0.1:11434` |
| `OLLAMA_MODEL` | Модель LLM | `qwen2.5-coder:7b` |
| `LLM_BASE_URL` | Опциональный OpenAI-совместимый endpoint (перекрывает `OLLAMA_HOST`) | *(пусто)* |
| `LLM_MODEL` | Опциональное имя модели на `LLM_BASE_URL` (перекрывает `OLLAMA_MODEL`) | *(пусто)* |
| `LLM_API_KEY` | Опциональный Bearer-токен для `LLM_BASE_URL` (маскируется в логах) | *(пусто)* |
| `AGENT_MODE` | Режим агента: `single_turn` (детерминированный сбор фактов + 1 LLM-вызов) или `react` (multi-turn tool calling) | `single_turn` |
| `LLM_INPUT_COST_PER_1M_USD` / `LLM_OUTPUT_COST_PER_1M_USD` | Справочные ставки для оценки equivalent cost по реальным токенам | `0.15` / `0.60` |
| `OLLAMA_TIMEOUT_SECONDS` | Таймаут запроса к LLM (сек.) | `120` |
| `MAX_CONCURRENT_INFERENCES` | Лимит параллельных запросов к GPU | `1` |
| `EMBEDDING_MODEL` | Модель эмбеддингов FastEmbed (единая ONNX-модель локально и в CI, без Ollama) | `Qwen/Qwen3-Embedding-0.6B-Q` |
| `EMBEDDING_ONNX_PATH` | Opt-in путь к локальному `model_fp16.onnx` (LoRA) с соседним `tokenizer.json` | *(пусто)* |
| `EMBEDDING_WHOLE_RUNBOOK` | Opt-in индексация 1 цельного документа на ранбук (`<= 1600` символов, профиль LoRA `v9`) | `false` |
| `FASTEMBED_CACHE_DIR` | Постоянный каталог кэша модели | `./data/fastembed_cache` |
| `COSINE_THRESHOLD` | Опциональный жёсткий порог отсечки дистанции (по умолчанию выключен — ранжирование через RRF + `SRE-Jev`) | *(пусто / `None`)* |
| `RRF_K` | Параметр слияния рангов Reciprocal Rank Fusion | `60` |
| `RERANKER_ENABLED` | Включить опциональный CPU cross-encoder реранкер поверх top-K RRF | `false` |
| `RERANKER_MODEL` | Модель `fastembed` `TextCrossEncoder` | `Xenova/ms-marco-MiniLM-L-6-v2` |
| `RERANK_TOP_K` | Количество RRF-кандидатов, подаваемых в реранкер | `10` |
| `CHUNK_MAX_CHARS` | Макс. размер чанка при индексации ранбука (символов) | `1200` |
| `CHUNK_OVERLAP_CHARS` | Перекрытие между соседними чанками (символов) | `150` |
| `MAX_CONTEXT_RUNBOOK_CHARS` | Жёсткий бюджет текста ранбука в промпте LLM (приоритет `Remediation`) | `5000` |
| `API_KEY` | Опциональный ключ `X-API-Key` для защищённых роутов (`/analyze`, `/incidents`, `/approvals`, `/topology`, `/runbooks`, `/drafts`, `/feedback`, `/webhooks/alertmanager`, `/alerts/queue`) | *(пусто)* |
| `ALLOW_UNAUTHENTICATED` | Fail-closed переключатель: при `false` и пустом `API_KEY` защищённые роуты возвращают `503` | `true` |
| `DEMO_MODE` | При `false` недоступный TCP-порт честно возвращает `UNKNOWN` без фейковых метрик | `false` |
| `PROMETHEUS_URL` / `LOKI_URL` / `K8S_API_URL` | Опциональные read-only коннекторы (`query` + `query_range` / `query_window` с `sanitize_log()`; при пустом URL возвращают `not_configured`) | *(пусто)* |
| `MULTIMODAL_LIVE_LOGS_ENABLED` | Опциональный сбор `service_log_anomalies` (`poisson_wald`) из Loki в `webhook_worker.py` (opt-in по итогам Wave 5) | `false` |
| `ALERT_DEDUP_TTL_SECONDS` | TTL-окно дедупликации повторяющихся алертов Alertmanager (сек.) | `300` |
| `STATE_DB_PATH` | Путь к SQLite БД для дедупликации, истории инцидентов и аудита HITL | `./data/state.db` |
| `EVENT_LOGS_PATH` | Путь к CSV-журналу событий для Process Mining (DFG) | `./data/event_logs/historical_traces.csv` |
| `JEV_ENABLED` | Включить CPU-роутер `SRE-Jev` (`FAST_PATH` / `SLOW_PATH` / `SAFE_ABSTAIN`) | `true` |
| `JEV_MODEL_PATH` | Путь к JSON-артефакту роутера (`router_model.json` = `v7.1_prod`, `router_model_v9_lora.json` = opt-in `v9`) | `./data/jev_models/router_model.json` |
| `JEV_EXEMPLAR_PATH` | Путь к общей памяти эталонов `ExemplarMemory` (`.db` включает SQLite WAL, `.json` — legacy JSON) | *(см. `.env.example`)* |
| `JEV_EXEMPLAR_SIM_THRESHOLD` | Порог косинусного сходства 1-shot `ExemplarMemory` (`0.80` для base, **`0.90`** для LoRA `v9`) | `0.80` |
| `JEV_FINGERPRINT_POLICY` | Политика структурного отпечатка перед `FAST_PATH`: `lenient` (неполный отпечаток пропускается с пометкой), `strict` (неполный блокируется), `off` (гейт выключен) | `lenient` |
| `JEV_PROBE_POLICY` | Политика verification probe перед `FAST_PATH`: `abstain` (недоступная проба блокирует), `allow_unverified` (пропускает с пометкой `unverified`) | `abstain` |
| `JEV_PROBE_MISSING_POLICY` | Ранбуки без блока `verification-probe`: `allow` (как раньше) или `abstain` (блокировать `FAST_PATH`) | `allow` |
| `JEV_PROBE_ENABLED` | Включает live-адаптеры verification probe | `true` |
| `JEV_PROBE_TIMEOUT_SECONDS` | Таймаут выполнения read-only пробы (сек.) | `3.0` |
| `JEV_PROBE_DOCKER_CONTAINERS` | Соответствие `service=container` через запятую для `docker_exec`/`postgresql`/`redis` | *(пусто)* |
| `JEV_PROBE_PG_DSN` / `JEV_PROBE_PG_USER` / `JEV_PROBE_PG_DATABASE` | Подключение read-only PostgreSQL-пробы (DSN маскируется в логах) | *(пусто)* / `app` / `shop` |
| `JEV_PROBE_REDIS_URL` | URL read-only Redis-пробы (маскируется в логах) | *(пусто)* |
| `JEV_PROBE_K8S_NAMESPACE` | Namespace по умолчанию для `kubernetes_exec` | `default` |
| `JEV_PROBE_PROMETHEUS_URL` | URL Prometheus для `prometheus`-адаптера | *(пусто)* |
| `JEV_CONFIDENCE_THRESHOLD` | Fallback-порог вероятности для `FAST_PATH` (перекрывается `tau_hi` внутри JSON-артефакта) | `0.90` |
| `TELEGRAM_BOT_TOKEN` | Токен Telegram-бота (маскируется в логах) | *(пусто)* |
| `ALLOWED_TELEGRAM_CHAT_IDS` | Опциональный allowlist chat ID через запятую | *(пусто)* |
| `MAX_UPLOAD_BYTES` | Максимальный размер файла в боте (байт) | `1048576` (1 МБ) |

---

## Телеметрия, Alertmanager Webhook и MCP-сервер

### Prometheus `/metrics`
Эндпоинт `GET /metrics` отдаёт операционные метрики в стандартном формате `text/plain; version=0.0.4` (без дополнительных зависимостей):
- `http_requests_total{method,path,status}` — счётчик HTTP-запросов по шаблону `route.path` (`unmatched` для 404, защита от cardinality explosion)
- `inference_errors_total{kind="busy_429"|"unavailable_503"}` — перегрузка очереди GPU и таймауты LLM
- `inference_duration_by_route_seconds_{bucket,sum,count}{route="FAST_JEV"|"SLOW_REACT_PM"}` — гистограмма задержек по маршруту (плюс общие `inference_duration_seconds_sum` / `_count`)
- `runbook_abstentions_total` — отказы LLM от нерелевантных кандидатов RAG (`runbook_relevant=False`)
- `dangerous_commands_flagged_total` — срабатывания `CommandRiskGuardrail`
- `fingerprint_gate_total{status="match"|"mismatch"|"incomplete"|"invalid"|"off"}` — исходы структурного отпечатка перед `FAST_PATH`
- `verification_probe_gate_total{status="confirmed"|"contradicted"|"unavailable"|"unverified"|"not_declared"|"invalid"}` — исходы verification probe перед `FAST_PATH`
- `alertmanager_alerts_total{outcome="analyzed"|"deduplicated"|"ignored"|"error"}` — статистика входящих алертов

### Alertmanager Webhook и персистентное состояние (`SQLiteStateStore`)
`POST /api/v1/webhooks/alertmanager` принимает стандартный JSON-payload Prometheus Alertmanager v4:
- по умолчанию отвечает **`202 Accepted`**, ставит задачу в персистентную SQLite-очередь **`alert_queue`** (воркер в `lifespan`, восстановление зависших задач при рестарте, `PRAGMA busy_timeout=5000`, ретраи на `busy`, просмотр счётчиков через `GET /api/v1/alerts/queue`); флаг `?sync=true` включает синхронный режим `200 OK`;
- после фонового триажа при заданных `TELEGRAM_BOT_TOKEN` и `ALLOWED_TELEGRAM_CHAT_IDS` отправляет best-effort HTML-уведомление в Telegram;
- алерты со статусом `resolved` игнорируются (`status: "ignored"`);
- повторяющиеся `firing`-алерты с тем же `fingerprint` в пределах `ALERT_DEDUP_TTL_SECONDS` пропускаются (`status: "deduplicated"`);
- дедупликация, история инцидентов (`GET /api/v1/incidents`) и аудит подтверждений (`POST /api/v1/approvals`, `GET /api/v1/approvals`) сохраняются в SQLite (`STATE_DB_PATH`, WAL-режим, stdlib `sqlite3`);
- защищается тем же `X-API-Key` (`API_KEY`), что и остальные маршруты.

### Готовый стек мониторинга (Docker Compose profile `monitoring`)
```bash
docker compose --profile monitoring up --build -d
```
Дополнительно поднимает **Prometheus** (`:9090`), **Alertmanager** (`:9093`) и **Grafana** (`:3000`) с готовыми конфигами из `monitoring/` и авто-провижинингом дашборда `AIOps Incident Triage Overview`.

### Human-in-the-loop (HITL) и 3-уровневый Safety Net
`CommandRiskGuardrail` классифицирует каждую команду на 3 уровня (`SAFE_READONLY` / `NEEDS_APPROVAL` / `DESTRUCTIVE_BLOCKED`; неизвестные команды по fail-safe попадают в `NEEDS_APPROVAL`). Для `NEEDS_APPROVAL` и `DESTRUCTIVE_BLOCKED` Telegram-бот показывает инлайн-кнопки **«✅ Подтвердить» / «❌ Отклонить»** и кнопку **`👍 Помогло`**. Решение оператора записывается в аудит-лог (`approval_audit` / `POST /api/v1/approvals`) — команды **никогда не выполняются автоматически**.

### Каскадный роутер `SRE-Jev`, Process Mining и самообучение
- **`SRE-Jev` (`src/jev/`):** главный компонент проекта — калиброванный 3-зонный CPU-роутер (`FAST_PATH` / `SLOW_PATH` / `SAFE_ABSTAIN`, 0 MB VRAM, безопасные JSON-веса без `pickle`):
  - **Жёсткий предохранитель:** при `service_mismatch == 1` кандидат сразу блокируется в `SAFE_ABSTAIN` (не попадает ни в `FAST_PATH`, ни как якорная подсказка в LLM).
  - **Слой 1 — `ExemplarMemory` (1-shot kNN, SQLite WAL):** ловит подтверждённые повторы и переводы с 1-го примера за `<1 ms` (требует совпадения `embedding_model`, `best_pos_source == top_source` и победы над негативными эталонами). В `ExemplarRecord` и SQLite-колонке `fingerprint_json` хранится структурный отпечаток; несовместимые sibling-примеры (`lock_timeout` vs `statement_timeout`) не смешиваются, старые примеры без отпечатка остаются совместимыми.
  - **Гейт перед `FAST_PATH` — структурный отпечаток + verification probe:** перед выдачей ранбука без LLM проверяются `(service, dependency, error_class, http_code, config_key, log_template)` и read-only проба из блока `verification-probe` в ранбуке. `mismatch`, `contradicted` и `invalid` всегда блокируют `FAST_PATH`; неполный отпечаток и недоступная проба управляются `JEV_FINGERPRINT_POLICY` / `JEV_PROBE_POLICY` / `JEV_PROBE_MISSING_POLICY`. Дефолты (`lenient` / `abstain` / `allow`) сохраняют прежнее поведение для ранбуков без метаданных. Авторство блоков: [docs/RUNBOOK_AUTHORING.md](docs/RUNBOOK_AUTHORING.md); офлайн-оценка: [docs/VERIFIED_FAST_PATH_EVAL.md](docs/VERIFIED_FAST_PATH_EVAL.md).
  - **Слой 2 — параметрический `SRE-Jev` (строго холодный `(0,0,0)` вход без `exemplar_*`):** свёрнутый линейный JSON поверх **`[q, q * d, |q - d|, x12]` (`3,084` веса, `0 ms MiniLM`)** с Platt- и конформной калибровкой `tau_hi/tau_lo`.
  - **Дефолт в git:** `data/jev_models/router_model.json` = **`v7.1_meta_s12_fq_no_rr@0.000`** (`107.2 KB`, `tau=0.93`, `R6: 15/70, 1 FP`, `Real240: 4/18, 0 FP`, `SO_625: 3/625 = 0.48%`).
  - **Opt-in `v4.0.0` (`LoRA` + цельные ранбуки):** `data/jev_models/router_model_v9_lora.json` (`113.6 KB`, `tau=0.74`, **`Real240 PR-AUC = 0.885`**, топ-10 = `10/10, 0 FP`, **`R6: 23/70, 1 FP`**, `SO_625: 4/625 = 0.64%`), защищён **двойным замком** (`embedding_model = "Qwen/Qwen3-Embedding-0.6B-LoRA-v1"` + `requires_onnx = true`). Подробная история `v1 → v9`: [docs/SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md).

#### Честная точность `SRE-Jev v9 + LoRA`: не по всем логам подряд, а по обученным ранбукам
**Итог по всем `132` кейсам, на которые в базе был реальный ранбук (`Real240 + real_v6_test + E2E69`):**
- **Правила (`strict_rule`):** поймали **`43/132` (`32.6%`)** — и **`38` раз ошиблись** (почти **каждый второй ответ — ложный**).
- **`SRE-Jev v9 + LoRA`:** поймал **`49/132` (`37.1%`)** — и ошибся всего **`2` раза** (**в 19 раз меньше ошибок**, точность **`96%`**, **`0` чужих ранбуков**!).

В `train` положительные примеры покрывают `91/100` ранбуков (`69` — с реальными SO-постами, остальные — перефразы `dev_exp`). На всех трёх наборах **`wrong_rb_fp = 0`** (ни одного неверного ранбука в `FAST_PATH`):

| Набор (всего) | Есть реальный ранбук | Обучались (`seen` / `real SO`) | Потолок ретривера (`top-1`) | `strict_rule` (`TP`, `FP`, `Prec`) | **`v9 + LoRA`** (`все` / `seen` / `real SO`) | `v9` `FP` |
|---|---:|---|---:|---|---|---|
| **`Real240`** (`240`, 2019–2026) | `18` (`222` без ранбука!) | `17` / `7` *(5 — по 1–2 шт.)* | `16/18` | `7/18`, **`14` FP** (`33.3%`)* | **`5/18`** / `4/17` / `0/7` *(+`1/1` zero-shot)* | **`0`** (`0` wrb) |
| **`real_v6_test`** (`158`, 2020–2026) | `70` | **`70`** / `48` | **`65/70`** (`92.9%`) | `36/70`, **`24` FP** (`60.0%`) | **`23/70` (`35.4%` от `top-1`)** / `23/70` / **`16/48`** | **`1`** (`0` wrb, `95.8%`) |
| **`E2E69`** (`69`, EN+RU перефразы) | `44` | **`44`** / `34` | **`42/44`** (**`RU 21/21`**) | **`0/44`**, `0` FP (`0%`) | **`21/44` (`50.0%` от `top-1`)** / `21/44` / **`17/34`** | `1`† (`0` wrb) |

*\*На собственном чанкованном `top-1` в Stage 12 было `6/18, 15 FP` (`28.6%`). †Единственный «FP» в `E2E69` — неразмеченный `SO_holdout` матч `postgresql_sequence_out_of_sync.md` (`p=0.940`).*

**Какие правила нужны, а какие нет:**
- **Жёсткий `strict_rule` как *самостоятельный роутер* больше не нужен** (`28.6–60%` Precision на реальных тикетах и `0/44` на перефразах). Его сигналы (`bm25_hit`, `service_match`, `has_fatal_keyword`, `has_exception_token`) работают **как признаки внутри `SRE-Jev`**.
- **Safety- и telemetry-правила остаются навсегда:** `CommandRiskGuardrail`, `service_mismatch == 1 → SAFE_ABSTAIN`, `LogSanitizer`, `RED/USE` / `config_drift`.
- **Вывод для прода:** технология рабочая — на `300–500` реальных инцидентах **одного** стека в HITL-цикле (`👍`/`👎` → `LoRA v2` + перекалибровка `cal`) recall и точность будут расти значительно быстрее, чем на разношёрстном StackOverflow.

**Почему сейчас ловим `37%` (`49/132`), а не `80%` — точная разбивка всех `83` пропусков:**
- **`44` (`33.3%`)** — главное бутылочное горлышко: **`p < 0.50`** (редкие ранбуки с 0–2 примерами в `train`, шумные/короткие формулировки без чёткого симптома, нет аугментаций `logfmt`/обрезанных трейсов в `LoRA`).
- **`27` (`20.5%`)** — цена безопасности `SO_625 <= 1%`: `0.50 <= p < 0.74` (роутер их уже узнаёт; при `tau=0.60` recall сразу растёт до **`66/132 = 50%`** при `3` FP, но `SO_625` выходит на `1.92%`).
- **`9` (`6.8%`)** — промах ретривера (не попали в `top-1` ещё до `SRE-Jev`).
- **`3` (`2.3%`)** — сработала защита `service_mismatch` (напр. алиасы сервисов).
- **`0` (`0.0%`)** — `agreement_gate` (`BM25/RRF/dense_margin`) не потерял ни одного кейса.
- **Process Mining — *experimental / prototype* (`src/mining/process_miner.py`):** обход `depends_on` из `config/services.json` + DFG-выжимка из `data/event_logs/historical_traces.csv` (`113` строк: `29` демо + `84` реальных Loghub-сессий, кэш по `st_mtime_ns`) на `networkx.DiGraph` (инструмент агента и MCP: `discover_process_trace`).
- **Draft-first Feedback и Shadow Swap (`POST /api/v1/feedback`, `GET /api/v1/runbooks/drafts`, `POST /api/v1/runbooks/drafts/{name}/promote`, `GET /api/v1/jev/status`):** `RunbookSynthesizer` санитизирует текст (`sanitize_log()`), комментирует `DESTRUCTIVE_BLOCKED` команды и сохраняет черновики в `data/runbooks_drafts/` (`verified: false`) — в боевую ChromaDB они попадают только после явного `promote`. `POST /api/v1/feedback` считает и сохраняет структурный отпечаток инцидента в `ExemplarMemory` и `feedback_dataset.jsonl`; синтезируемый черновик получает блок `incident-fingerprint`. Переобучение с фидбеком доступно через `python -m scripts.run_jev_ablation --with-feedback --save` (`sample_weight=2.0`) и `SREJevTrainer` (**Atomic Shadow Swap**). Живой замкнутый цикл «cold Teacher → human approve → promote + feedback → SRE-Jev replay» на `unseen_v3`: [docs/LIVE_DISTILLATION_REPORT.md](docs/LIVE_DISTILLATION_REPORT.md).

### MCP-сервер (Model Context Protocol)
Файл `src/mcp_server.py` реализует stdio JSON-RPC 2.0 сервер (`initialize`, `tools/list`, `tools/call`) поверх тех же инструментов (`search_knowledge_base`, `check_service_health`, `parse_log_stacktrace`) без внешних зависимостей.

Пример подключения в Cursor / Claude Desktop (`mcp.json`):
```json
{
  "mcpServers": {
    "incident-triage-agent": {
      "command": "python",
      "args": ["-m", "src.mcp_server"]
    }
  }
}
```

### Встроенный Web Ops Dashboard (`GET /ui`)
После запуска API откройте `http://localhost:8000/ui` — лёгкая панель без Node/npm-сборки со статусом `SRE-Jev`, формой живого триажа (`POST /api/v1/analyze`, с опциональным заголовком `X-API-Key`, пробрасываемым на все защищённые запросы), кнопками **`👍 Helpful / 👎 Not Helpful`** (`POST /api/v1/feedback`), кнопкой **Refresh**, историей инцидентов (`GET /api/v1/incidents`), таблицей аудита HITL-подтверждений (`GET /api/v1/approvals`), панелью топологии и DFG (`GET /api/v1/topology`) и поиском по каталогу из **100** проверенных ранбуков.

### Замкнутый контур алертинга (Closed-Loop Demo)
Файл [`monitoring/alerts.yml`](monitoring/alerts.yml) подключён к Prometheus и Docker Compose (`--profile monitoring`) и определяет 3 правила:
- `HighInferenceBackpressure` — всплеск ошибок очереди GPU (`busy_429` / `unavailable_503`);
- `HighRunbookAbstentionRate` — доля отказов от нерелевантных ранбуков;
- `DangerousCommandsDetected` — срабатывания `CommandRiskGuardrail`.

Проверка сквозного сценария:
```bash
docker compose --profile monitoring up --build -d
# Отправка тестового Alertmanager-вебхука (с X-API-Key, если задан API_KEY):
curl -X POST http://localhost:8000/api/v1/webhooks/alertmanager \
  -H "Content-Type: application/json" \
  -d '{"alerts":[{"status":"firing","fingerprint":"demo-1","labels":{"alertname":"HighInferenceBackpressure","service":"postgresql","severity":"critical"},"annotations":{"summary":"FATAL: remaining connection slots are reserved for non-replication superuser connections"}}]}'
# Просмотр истории инцидентов и HITL-аудита:
curl http://localhost:8000/api/v1/incidents?limit=5
curl http://localhost:8000/api/v1/approvals?limit=5
```
Те же данные отображаются в реальном времени в Web Ops Dashboard (`http://localhost:8000/ui`).

---

## Проверки и CI

```bash
ruff check .
pytest -v
```

GitHub Actions (`.github/workflows/ci.yml`) автоматически запускает `ruff check .`, индексацию ранбуков (`index_runbooks.py --clean`), `pytest -v` (**310** проверок в **42** файлах), `promtool check rules /monitoring/alerts.yml` и `docker-smoke` (`/live` и `/metrics`).

---

## Лицензия

- **Исходный код (`src/`, `scripts/`, `tests/`):** [MIT License](LICENSE).
- **Ранбуки в `data/runbooks/`, адаптированные из StackOverflow:** распространяются с указанием ссылок на источники под лицензией **CC BY-SA** (в соответствии с условиями StackExchange).
