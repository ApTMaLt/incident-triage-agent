# Hybrid Cost-Cascade SRE Triage (`v4.3.0`)

Локальный (on-premise) **telemetry-first** ИИ-агент для триажа инцидентов и безопасного подбора команд восстановления. Главная практическая ценность **`SRE-Jev`** — **не экономия копеек на облачной Flash-LLM**, а **выживание в alert storm на локальном GPU** (CPU-роутер не занимает `MAX_CONCURRENT_INFERENCES=1` и не отдаёт `429`), **air-gapped / on-prem приватность** и **детерминированная выдача одобренного людьми ранбука без галлюцинаций** (`~1–4 s` на CPU с `Qwen3` + read-only пробой, `0 MB VRAM`). Удалённая **Teacher LLM** вызывается только на новых/спорных инцидентах под контролем человека (**HITL**).

![Hybrid Cost-Cascade SRE Triage v4.3.0 Overview](docs/images/01_hero_v430.png)

---

## Как работает `SRE-Jev` (главная идея проекта)

Жёсткие текстовые правила (`strict_rule`) на реальных новых инцидентах ошибаются почти в **половине срабатываний** и полностью слепы к перефразам. **`SRE-Jev`** работает как калиброванный **локальный «фейсконтроль» (System-1)** между поиском по ранбукам и дорогой LLM:

![How SRE-Jev Works — System-1 Architecture](docs/images/02_sre_jev_architecture.png)

- **Слой 1 — `ExemplarMemory` (SQLite WAL):** именно этот слой (косинусный kNN, *а не* параметрический `SRE-Jev`) обучается **после 1-го `👍`** и ловит повторы/переводы за `~0.08 ms` поиска (с замком `embedding_model`, проверкой `source_file`, TTL, `origin`, `fingerprint_json` и блокировкой негативами).
- **Слой 2 — параметрический `SRE-Jev` (строго холодный вход без `exemplar_*`):** компактная линейная модель в JSON (`107.2 KB` для дефолта `v7.1_prod`, `254.3 KB` для opt-in `v10.2` с `runbook_bg_stats` и `zcol_gate`, без `pickle`) поверх полного семантического взаимодействия пары `[запрос, запрос × ранбук, |запрос − ранбук|, 12 сигналов ретривера]` с Platt- и конформной калибровкой. Переобучается офлайн при накоплении **`+50–100`** оценок. Серая зона может безопасно отдавать только `SAFE_READONLY` диагностику через opt-in `FAST_ASSIST` (`JEV_ASSIST_ENABLED`, `0 ms` поверх уже посчитанного вектора).
- **Гейт перед `FAST_PATH` — структурный отпечаток + verification probe:** перед выдачей ранбука без LLM проверяются `(service, dependency, error_class, http_code, config_key, log_template)` и read-only проба из блока `verification-probe` в ранбуке. `mismatch`, `contradicted` и `invalid` всегда блокируют `FAST_PATH`; неполный отпечаток и недоступная проба управляются `JEV_FINGERPRINT_POLICY` / `JEV_PROBE_POLICY` / `JEV_PROBE_MISSING_POLICY`. Дефолты (`incomplete_to_assist` / `abstain` / `allow`) — fail-closed для конфликтов и недоступной пробы, а `incomplete` без противоречий безопасно понижается до read-only `FAST_ASSIST`. Авторство блоков: [docs/RUNBOOK_AUTHORING.md](docs/RUNBOOK_AUTHORING.md); офлайн- и E2E-оценка: [docs/VERIFIED_FAST_PATH_EVAL.md](docs/VERIFIED_FAST_PATH_EVAL.md).
- **Какие правила оставляем навсегда:** `CommandRiskGuardrail`, `service_mismatch → SAFE_ABSTAIN`, `LogSanitizer`, чтение фактов телеметрии и `config_drift`.

### Что и когда обучать: `ExemplarMemory` → `SRE-Jev` → `LoRA`

Роли разделены: **`SRE-Jev`** — лёгкий «судья» (`107–254 KB` поверх векторов), **`LoRA`** — «глаза» самого энкодера.

| Уровень | Когда обновлять | Цена | Что даёт |
|---|---|---|---|
| **`ExemplarMemory`** (kNN) | Непрерывно, после каждого `👍` | `0 s` (запись в SQLite) | Мгновенно ловит повторы и переводы подтверждённых инцидентов |
| **`SRE-Jev`** (JSON-роутер) | Раз в неделю или каждые **`+50–100`** `👍`/`👎` | `~20 s` на CPU (без GPU) | Перекалибрует пороги `tau_hi/tau_lo` и уточняет границу под свой стек |
| **`LoRA`** (энкодер `Qwen3-0.6B`) | Когда **`SRE-Jev` упёрся в потолок** (`+300–500` реальных инцидентов) | `~12 min` на GPU | Реально раздвигает классы в векторном пространстве |

> **Почему сначала не копить вечно данные в `SRE-Jev`:** добавление `+300` трудных реальных кейсов (`al_v8`) в `SRE-Jev` на **замороженном** энкодере упёрлось в плато (`Real240 PR-AUC: 0.682 → 0.698`, `R6 PR-AUC: 0.800 → 0.798`), а дообучение **`18 MB LoRA v1`** подняло тот же `SRE-Jev` (`v10.1` → `v10.2` с `Symptom-Only dense + Full-text BM25 + z_col`) до **`Real240 PR: 0.833 (+0.151)`**, **`R6: 15/70 → 28/70 (1 FP)`**, **`RU top-1: 19/21 → 21/21`** и обрушило сходство sibling-ранбуков того же сервиса с `0.384` до `0.054`. (На Colab T4 проверена и **`LoRA v3`** с OOD-tail hinge — честно отклонена из-за регрессии `RU T1`; **`Jina LoRA v2 full36`** оставлена строго opt-in для `FAST_ASSIST` — см. Stage 23 в [SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md).)

![What and When to Train: ExemplarMemory -> SRE-Jev -> LoRA](docs/images/04_training_loop.png)

---

## Итоговые результаты (честные замороженные тесты)

![SRE-Jev vs Rigid Rules on 132 Covered Cases](docs/images/03_jev_vs_rules.png)

| Задача | Результат | Подробнее |
|---|---|---|
| **Надёжность `SRE-Jev` vs правила** (`132` реальных и перефразированных кейса с ранбуком в базе) | Правила: **`43/132` (`32.6%`) и `38` ошибок** (47% ложных). Opt-in `v10.1 + LoRA v1` (`hybrid sum_rrf`): **`50/132` (`37.9%`) и всего `2` ошибки** (`0` чужих ранбуков, **`0.33%`** FP на `608` чистых SO-негативах, **`0.96%`** на legacy `625`) | [SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md) |
| **Реальные тикеты из будущего** (обучение ≤2018, тест 2019–2026) | Default в git (`v7.1`, FastEmbed): **`22%` / `21%` recall**, **`0–1` FP** (`100%` / `94%` Prec). Opt-in `v10.1 + LoRA v1`: **`28%` / `31%` recall**, **`0–1` FP** (`100%` / `95.7%` Prec) | [SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md) |
| **Жёсткие перефразы EN + RU** (`44` кейса, где правила = `0/44`) | Default `v7.1`: **`17/44` (`0` FP)**. Opt-in `v10.1 + LoRA v1`: **`23/44` (`52.3%`, `1` FP, `0` wrb)**; потолок ретривера с LoRA **`42/44` (`RU 21/21`)** | [SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md) |
| **Живой in-stack Docker-стек** (`in_stack_v1`, `336/336`, `TEST n=144` со сдвигом `/orders → /billing` и форматов) | Правила: `47/102` (`46.1%`). `v10.1_cold`: `39/102` (`100%` Prec, `42/42` OOD). **`v10.1 + 1-shot (>= 0.85)`:** **`74/102` (`72.5%`, `100%` Prec, `0` FP, `42/42` OOD)** | [SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md) |
| **Opt-in `v10.2 + LoRA v1` (`Symptom-Only dense + Full-text BM25 + z_col`, `0 ms` CPU)** | `Real240 + real_v6` (`88` позитивов, `310` негативов) + `SO_608_clean`: **`FAST_PATH = 31/88 (35.2%)`** (`r240 3/18 FP=0/222`, `rv6 28/70 FP=1/88`, `SO 1/608 = 0.16%`, `wrb=0`); **`FAST_ASSIST = 46/88 (52.3%)`** (`SO 1/608 = 0.16%`, `wrb=0`) | [SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md) |
| **Живой Docker-контур (PR #10, `48` сбал. `TEST`, `raw+json`, `18` эталонов, `VerificationProbeGate`)** | **`CLEAN_L1`:** `FAST_PATH` **`28/34 (82.4%)`**, `FAST_PATH+ASSIST` **`32/34 (94.1%)`**; **`AUTO`:** `15/34 (44.1%)` / `22/34 (64.7%)`. Везде **`WRB = 0`, `OOD_FP = 0/14`**, `p50 = 1.84 s` (шторм 5 алертов: `10.3 s` vs `~250 s` Ollama) | [SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md) |
| **Аудит разметчика** (`Gemini` vs `deepseek-v4.1-flash`, слепой кросс-модельный, `n=100`*) | 4-class **`κ = 0.750`** (`82%`), binary **`κ = 0.866`** (`94%`), совпадение ID ранбука **`31/31` (`100%`)** | [judge_cross_model_audit_n100.json](benchmarks/results/judge_cross_model_audit_n100.json) |
| **Внешний `RCAEval RE1–RE3`** (локализация корневой причины) | Метрики: **`127/165` (`77.0%` T1)**. + Трейсы: **`99/120` (`82.5%` T1)**. + Логи (opt-in `poisson_wald`): **`80/114` (`70.2%` T1)** | [RCAEVAL_BENCHMARK.md](docs/research/RCAEVAL_BENCHMARK.md) |
| **Docker Chaos & Live L4** (`unseen_v2/v3/v4`, `incident_factory`) | RED L1 **`6/6`**, **`7/8`**, **`6/6`**; `config_drift` **`4/4`**; безопасное восстановление Track A/B/C через `CommandRiskGuardrail` | [INCIDENT_FACTORY_REPORT.md](docs/research/INCIDENT_FACTORY_REPORT.md) |
| **Cost-Cascade & Distillation** (`deepseek-v4.1-flash`, реальные токены) | `single_turn` даёт то же качество, что `react`, за **`0.5×` токенов**; после одобрения человеком повторные кейсы закрываются локально за `$0.00` | [COST_CASCADE_DEEPSEEK_V2_REPORT.md](docs/research/COST_CASCADE_DEEPSEEK_V2_REPORT.md) |

*\*Независимый кросс-модельный аудит другого семейства LLM, не ручная разметка человеком.*

### Живой in-stack Docker-тест (`in_stack_v1`, `336/336` эпизодов)

Помимо «зоопарка» разнородных постов StackOverflow, мы проверили **`SRE-Jev`** в условиях реальной компании — на одном живом стеке [`incident_factory`](incident_factory/docker-compose.yml) (`nginx` + `postgres` + `redis` + `order-svc` + `billing-svc` + `toxiproxy` + `prometheus`).

**Как проводили тест (без утечек и самообмана):**
- **24 реальных сценария** с настоящими HTTP-пробами, логами контейнеров, Prometheus-дельтами и `readonly_probe` (`config_drift`): **`15` покрытых ранбуков** (пул/дедлоки/права/sequence в PG, `413/502/504/403/bind:80` в Nginx, `OOM/WRONGTYPE/MISCONF/refused` в Redis), **`7` непокрытых OOD** (`lock_timeout`, `idle_in_tx`, `statement_timeout`, `syntax_error`, `maxclients`, `wrongpass`, `404` — должны уходить в `SAFE_ABSTAIN`/`SLOW_PATH`) и **`2` каскада** (`pg_down → order+billing`, `redis_latency → checkout_hold`).
- **336/336 эпизодов** (`14` вариаций на сценарий), все подтверждены живым сбоем и автоматическим откатом (`manifested = 336/336`, `rollback_ok = 336/336`, `11m57s`).
- **Жёсткий сплит по условиям, а не случайный:**
  - `TRAIN (144)` — эндпоинт `/orders`, базовые параметры, сырые логи;
  - `CAL (48)` — другие числовые пороги/ключи (подбор `tau`);
  - **`TEST (144)`** (`102` покрытых + `42` OOD) — другой сервис **`/billing`**, невиданные имена ролей/ключей/лимитов и **сдвиг формата логов** (`raw`, `json`, `logfmt`, `truncated`).

**Результаты на замороженном `TEST (n = 144)`** (режим с `preferred_service` promotion, как в живом `RunbookRetriever`; `top-1` ретривера — **`92/102 = 90.2%`**):

| Режим | Поймано (`102`) | Precision | `OOD Abstain` (`42`) | Чужой ранбук (`wrb`) |
|---|---:|---:|---:|---:|
| `strict_rule` *(правила)* | `47/102` (`46.1%`) | `100.0%` | `42/42` (`100.0%`) | `0` |
| `v10.1_cold` *(0 примеров со стека)* | `39/102` (`38.2%`) | **`100.0%`** | **`42/42` (`100.0%`)** | **`0`** |
| **`v10.1 + 1-shot (>= 0.90)`** | **`62/102` (`60.8%`)** | **`100.0%`** | **`42/42` (`100.0%`)** | **`0`** |
| **`v10.1 + 1-shot (>= 0.85)`** | **`74/102` (`72.5%`)** | **`100.0%`** | **`42/42` (`100.0%`)** | **`0`** |
| `v10.1 + 1-shot (>= 0.80)` | `85/102` (`83.3%`) | `97.7%` | `40/42` (`95.2%`) | `0` |
| `instack_retrain` *(6 примеров/класс)* | `89/102` (`87.2%`) | `93.7%` | `42/42` (`100.0%`) | `6` |

- Медиана уверенности `v10.1_cold`: **`cov p50 = 0.661` vs `ood p50 = 0.017`** (**39× зазор**). Уже с **1 `👍` на тип сбоя** (`>= 0.85`) система закрывает **`72.5%` сбоев стека со `100%` точностью, `0` ложных OOD и `0` чужих ранбуков**, а при дообучении на 6 примерах упирается в потолок ретривера (`89/92`).
- *Честная оговорка:* таблица выше — верхняя граница **до** `IncidentFingerprint` / `VerificationProbeGate` (в живом `run_fast_path()` см. сквозную таблицу ниже). Она **не заменяет** проверку устойчивости к новым версиям/сбоям на `Real240 / real_v6_test / SO_608_clean` (а порог `>= 0.85` / `>= 0.90` и `tau_hi` в проде нельзя опускать только по локальному `cal=48` — иначе появляются ошибки между соседними ранбуками).

#### Сквозной прогон `in_stack_v1` через реальный `run_fast_path()` (`v10.2` + `incomplete_to_assist` + 3 ресурсные пробы в `data/runbooks/`)

Воспроизведение: `python scripts/eval_instack_e2e_fast_path.py` (результат: [instack_e2e_fast_path_v10_2.json](benchmarks/results/instack_e2e_fast_path_v10_2.json)). Все 6 строк — **`FAST_PATH WRB = 0`**, **`FAST_PATH OOD_FP = 0/42`**, **`FAST_ASSIST OOD_FP = 0/42`**:

| Конфигурация (`TEST n=144`) | `FAST_PATH` (`102`) | `FP W/O` | `FAST_ASSIST` (`102`, `SAFE_READONLY`) | `FA W/O` | `inc / zcol` | `probe_blocked` | `SLOW+ABST` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `auto_cold_default` (`abstain`) | `5/102` (`4.9%`) | `0/0` | `28/102` (`27.5%`) | `4/0` | `14/18` | `6` | `107` |
| `auto_1shot_default` (`>= 0.90`, `abstain`) | `11/102` (`10.8%`) | `0/0` | `22/102` (`21.6%`) | `4/0` | `14/12` | `11` | `107` |
| **`auto_1shot_allow_unav`** (`>= 0.90`) | **`22/102` (`21.6%`)** | **`0/0`** | **`22/102` (`21.6%`)** | `4/0` | `14/12` | `0` | `96` |
| `oracle_cold_default` (`abstain`) | `23/102` (`22.5%`) | `0/0` | `17/102` (`16.7%`) | `0/0` | `0/17` | `6` | `104` |
| `oracle_1shot_default` (`>= 0.90`, `abstain`) | `44/102` (`43.1%`) | `0/0` | `3/102` (`2.9%`) | `0/0` | `0/3` | `13` | `97` |
| **`oracle_1shot_allow_unav`** (`>= 0.90`) | **`57/102` (`55.9%`)** | **`0/0`** | **`3/102` (`2.9%`)** | **`0/0`** | `0/3` | `0` | `84` |

*(В `auto`, когда L1 возвращает общий `service=app`, `incomplete_to_assist` автоматически понижает `14` кейсов в безопасный `FAST_ASSIST` с кнопкой глубокого анализа — все `4` `FA WRB` это `nginx_504 → haproxy_route_timeout`, ни один не прошёл в `FAST_PATH`. Главный рычаг роста между `auto` `44/102` и `oracle` `60/102` — L1-обогащение сухих алертов логами из Loki.)*
- Воспроизведение: `python scripts/run_instack_benchmark.py --mode full` → `python scripts/eval_instack_benchmark.py --service-promo`.

---

## Быстрый старт (локально)

Требуется **Python 3.10+** (в CI — 3.12). По умолчанию всё работает **из коробки** на FastEmbed `Qwen/Qwen3-Embedding-0.6B-Q` и `router_model.json` (`v7.1_prod`) — **без** скачивания `1.14 GB` ONNX-весов.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env

# 1. LLM (Ollama или любой OpenAI-совместимый /v1 endpoint через LLM_BASE_URL)
ollama pull qwen2.5-coder:7b
ollama create qwen2.5-devops:7b -f Modelfile

# 2. Индексация 100 проверенных ранбуков в ChromaDB
python scripts/index_runbooks.py --clean

# 3. Запуск API + встроенного Web Ops UI (http://localhost:8000/ui) и Telegram-бота
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
python -m src.bot.bot
```

**Docker Compose:**
```bash
cp .env.example .env
docker compose up --build -d                                # + --profile monitoring для Prometheus/Alertmanager/Grafana
docker exec -it incident-triage-api python scripts/index_runbooks.py --clean
```

### Opt-in профиль `LoRA v1 + v10` (лучший recall/precision)
1. Скачайте `model_fp16.onnx` (`1.14 GB`), `tokenizer.json` и `qwen3_sre_lora_merged.tar.gz` из [GitHub Release `v4.0.0`](https://github.com/ApTMaLt/incident-triage-agent/releases/tag/v4.0.0) в `./data/external/lora_v1/`.
2. Задайте в `.env`:
   ```env
   EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B-LoRA-v1
   EMBEDDING_ONNX_PATH=./data/external/lora_v1/model_fp16.onnx
   EMBEDDING_WHOLE_RUNBOOK=true
   JEV_MODEL_PATH=./data/jev_models/router_model_v9_lora.json
   JEV_EXEMPLAR_SIM_THRESHOLD=0.90
   ```
   *(Артефакт защищён двойным замком `embedding_model` + `requires_onnx`: случайно запустить его на базовом `Qwen3` нельзя.)*
3. Пересоберите индекс (обязательно `--symptom-dense` для паритета с `v10.2` и `runbook_bg_stats`): `python scripts/index_runbooks.py --clean --whole --symptom-dense`.

---

## Ключевые переменные `.env`

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | OpenAI-совместимый endpoint (пусто → локальный `OLLAMA_HOST`) | *(пусто)* |
| `AGENT_MODE` | `single_turn` (1 вызов LLM) или `react` (multi-turn) | `single_turn` |
| `EMBEDDING_MODEL` | Модель FastEmbed ONNX на CPU (или имя LoRA-профиля) | `Qwen/Qwen3-Embedding-0.6B-Q` |
| `EMBEDDING_ONNX_PATH` / `EMBEDDING_WHOLE_RUNBOOK` | Opt-in локальный `model_fp16.onnx` + 1 документ на ранбук | *(пусто)* / `false` |
| `JEV_MODEL_PATH` | JSON-артефакт роутера (`router_model.json` или `router_model_v9_lora.json`) | `./data/jev_models/router_model.json` |
| `JEV_SHADOW_MODE` | Тихий сбор решений в `shadow_decisions.jsonl` (всегда `SLOW_PATH`, `0%` риска) | `false` |
| `JEV_PROFILE` | Единый пресет: `default`, `lora` (`v10.2 + LoRA v1 + --whole + FAST_ASSIST`), `shadow` (`JEV_SHADOW_MODE=true`), `strict` | `default` |
| `JEV_EXEMPLAR_PATH` / `JEV_EXEMPLAR_SIM_THRESHOLD` | `ExemplarMemory` (SQLite WAL `.db`) и порог 1-shot | `exemplar_memory.db` / `0.90` |
| `JEV_EXEMPLAR_TTL_DAYS` / `JEV_EXEMPLAR_MIN_APPROVALS` | TTL эталонов (автопродление при повторном `👍`) и порог подтверждений (`1-й 👍 → FAST_ASSIST`, `2-й → FAST_PATH`) | `90` / `2` |
| `JEV_EXEMPLAR_NORMALIZE_ENTITIES` | Плейсхолдер-нормализация (`false`, т.к. `-7.9 pp` на `LoRA v1`) | `false` |
| `JEV_ASSIST_ENABLED` / `JEV_ASSIST_THRESHOLD` | Opt-in `FAST_ASSIST` в серой зоне (`zcol_gate`, только `SAFE_READONLY` команды) | `false` / `0.55` |
| `JEV_STAGE15_ENABLED` / `JEV_AUDIT_SAMPLE_RATE` | Opt-in Stage-1.5 cross-encoder (`jina-reranker-v2`) и доля аудит-лога `FAST_PATH` | `false` / `0.05` |
| `RUNBOOKS_DIR` | Директория ранбуков (`data/runbooks` или `data/runbooks_annotated` с 100 `verification-probe`) | `./data/runbooks` |
| `JEV_FINGERPRINT_POLICY` | Гейт структурного отпечатка: `incomplete_to_assist` (дефолт: `match → FAST_PATH`, `incomplete → FAST_ASSIST`, конфликты → `SAFE_ABSTAIN`), `strict`, `veto` (только при чистом L1), `lenient`, `off` | `incomplete_to_assist` |
| `JEV_PROBE_POLICY` / `JEV_PROBE_MISSING_POLICY` | Verification probe: `abstain` / `allow_unavailable`; ранбуки без пробы: `allow` / `abstain` | `abstain` / `allow` |
| `JEV_PROBE_ENABLED` / `JEV_PROBE_TIMEOUT_SECONDS` | Live-адаптеры read-only проб и таймаут | `true` / `3.0` |
| `API_KEY` / `ALLOW_UNAUTHENTICATED` | Защита API через `X-API-Key` (**ставьте `false` в проде!**) | *(пусто)* / `true` |
| `PROMETHEUS_URL` / `LOKI_URL` / `JAEGER_URL` / `K8S_API_URL` | Опциональные read-only коннекторы (`not_configured` если пусто) | *(пусто)* |
| `POSTGRES_DSN` / `PGVECTOR_TABLE` | Opt-in HA-бэкенд (см. [docker-compose.ha.yml](docker-compose.ha.yml); пусто → SQLite + ChromaDB) | *(пусто)* |
| `MULTIMODAL_LIVE_LOGS_ENABLED` | Opt-in сбор лог-аномалий Loki (`poisson_wald`) | `false` |

Полный список — в [.env.example](.env.example).

---

## Интерфейсы

- **REST API + Swagger:** `http://localhost:8000/docs` (`/analyze`, `/incidents`, `/approvals`, `/runbooks/drafts`, `/feedback`, `/webhooks/alertmanager`, `/live`, `/ready`, `/metrics`).
- **Web Ops UI (без npm):** `http://localhost:8000/ui` — живой триаж, HITL-подтверждения, кнопки `👍`/`👎`, кнопка глубокого перетриажа (`force_slow_path`), панели **Exemplar Memory (`DELETE`)** и **Draft Runbooks (`Promote`)**, топология и поиск по ранбукам.
- **Telegram-бот (`aiogram 3`):** allowlist чатов, 3-уровневые бейджи риска, инлайн-кнопки одобрения.
- **MCP-сервер (`stdio`):** `python -m src.mcp_server` (инструменты поиска ранбуков, логов, Prometheus/Loki/Jaeger/K8s).

![Multimodal RCA and Telegram HITL Experience](docs/images/06_multimodal_hitl.png)

### Безопасность (`CommandRiskGuardrail` и `LogSanitizer`)

![3-Tier CommandRiskGuardrail and Live LogSanitizer](docs/images/05_safety_net.png)

---

## Честные ограничения

1. **Single-replica по умолчанию:** SQLite, ChromaDB, семафор GPU и воркер `alert_queue` живут внутри одного процесса `api` (`--workers 1`). При задании `POSTGRES_DSN` (требуется `psycopg[binary]`) **`PostgresStateStore` реально подключается** через `get_state_store()` (полный паритет API, `FOR UPDATE SKIP LOCKED`); **`PgVectorStore` (`src/rag/pgvector_store.py`) пока WIP** и не подключён к `get_shared_vector_store()` (ChromaDB остаётся локальной, см. пометку в [docker-compose.ha.yml](docker-compose.ha.yml)).
2. **Скромный холодный recall:** при жёстком `FPR <= 1%` даже на покрытых ранбуками реальных тикетах 60–78% запросов на холодном старте идут в `SLOW_PATH` к LLM (в бою это закрывают `ExemplarMemory` и дообучение на своих логах).
3. **Безопасность дефолтов и poisoning:** `ALLOW_UNAUTHENTICATED=true` оставлен для быстрого локального старта — при любом внешнем деплое ставьте `false` и задавайте `API_KEY`. В `ExemplarMemory` включён 2-уровневый anti-poisoning (`JEV_EXEMPLAR_MIN_APPROVALS=2`: 1-й `👍` → `FAST_ASSIST`, 2-й `👍` от другого оператора → `FAST_PATH`, `JEV_EXEMPLAR_TTL_DAYS=90`, авто-понижение при `force_slow_path`).
4. **Что пока не включено по умолчанию:** `run_readonly_probes()` (`config_drift`) пока не вызывается напрямую из `POST /api/v1/analyze` (используется в `eval_l4_sandbox.py` и `incident_factory`). Для синтеза черновика ранбука используйте кнопку `👍 + Draft Runbook` в `/ui` или `📝 + Черновик` в Telegram — эталон активируется только после `/promote`.

---

## Документация

- [ADAPT_TO_YOUR_STACK.md](docs/ADAPT_TO_YOUR_STACK.md) — **как за 10 минут подключить свои ранбуки и запустить 7-дневный `JEV_PROFILE=shadow` пилот**
- [scripts/README.md](scripts/README.md) — индекс операционных vs R&D-скриптов
- [PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md) — 1-страничная сводка проекта
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — схема модулей, потоки данных и модель деплоя
- [SRE_JEV_EXPERIMENT.md](docs/SRE_JEV_EXPERIMENT.md) — полный лабораторный журнал `SRE-Jev` (`v1 → v10`, дуэль `LoRA v1 vs v2`, разбор бутылочного горлышка, аудит `n=100`)
- [VERIFIED_FAST_PATH_EVAL.md](docs/VERIFIED_FAST_PATH_EVAL.md) — гейт `FAST_PATH` (отпечаток + probe): офлайн- и E2E-оценка, чувствительность к доступности проб
- [RUNBOOK_AUTHORING.md](docs/RUNBOOK_AUTHORING.md) — как размечать `incident-fingerprint` и `verification-probe` в ранбуках
- [COLAB_T4_DUEL_GUIDE.md](docs/research/COLAB_T4_DUEL_GUIDE.md) · [LORA_V3_TRAINING_PLAN.md](docs/research/LORA_V3_TRAINING_PLAN.md) — скрипты и план дуэли на Colab T4 (итог в Stage 23)
- [RCAEVAL_BENCHMARK.md](docs/research/RCAEVAL_BENCHMARK.md) — внешний бенчмарк `RE1–RE3` (метрики, трейсы, логи)
- [INCIDENT_FACTORY_REPORT.md](docs/research/INCIDENT_FACTORY_REPORT.md) — Docker chaos-фабрика и L4-восстановление
- [COST_CASCADE_DEEPSEEK_V2_REPORT.md](docs/research/COST_CASCADE_DEEPSEEK_V2_REPORT.md) · [LIVE_DISTILLATION_REPORT.md](docs/research/LIVE_DISTILLATION_REPORT.md) — экономика токенов и замкнутый цикл
- [BACKLOG.md](docs/research/BACKLOG.md) — бэклог и история ранних этапов
- [Ветка `research/archive`](https://github.com/ApTMaLt/incident-triage-agent/tree/research/archive) — полный R&D-архив (58 скриптов, Colab-ноутбук `LoRA`, 124 JSON-артефакта всех волн)

---

## Проверки и лицензия

```bash
ruff check .
pytest -q          # 428 passed, 4 skipped (56 files)
```

Код (`src/`, `scripts/`, `tests/`) — [MIT License](LICENSE). Ранбуки в `data/runbooks/`, адаптированные из StackOverflow, — **CC BY-SA** со ссылками на источники.
