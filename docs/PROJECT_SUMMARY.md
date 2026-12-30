# Project Summary — Hybrid Cost-Cascade SRE Triage

Короткая 1-страничная сводка проекта: **что это, зачем нужно, как устроено, что подтвердилось цифрами и что честно не сработало.**

## 1. Идея в одном абзаце

**Hybrid Cost-Cascade SRE Triage** — локальный (on-premise) **telemetry-first** инструмент для триажа инцидентов и безопасного подбора команд восстановления. Системная задача — **не гонять дорогую LLM на каждом повторяющемся алерте**:
- известные классы сбоев, `config drift`, каскады и подтверждённые инциденты закрываются **детерминированно / локально за `<0.1 s` и `$0.00`**;
- **опциональная удалённая frontier Teacher LLM** (OpenAI-совместимый API, штатный профиль — `deepseek-v4.1-flash`) вызывается только на **новых/непокрытых** инцидентах, усиленная фактами проб;
- человек (**HITL**) подтверждает команды и промотирует черновики ранбуков — команды `NEEDS_APPROVAL` и `DESTRUCTIVE_BLOCKED` **никогда не выполняются автоматически в проде**.

## 2. 4-слойная архитектура

1. **Детерминированное ядро (L1 / L2 / L3, `$0.00`, `<0.1 s`):**
   - `telemetry_localizer.py`: RED/USE-правила, `cascade_earliest_onset` (включая нулевые ошибки на корне), `sum(log1p(z))` (`3σ`) по произвольным сервисным метрикам.
   - `trace_localizer.py` *(stdlib)*: self-time и cycle-safe call-graph discounting (`caller_discount=0.5`).
   - `log_localizer.py` *(stdlib, opt-in)*: нормализация шаблонов (UUID/IP/hex/числа, включая `USD247.82`), `error_rate_series` + `novel_template_series`, калиброванный **two-sample Poisson-Wald** (`poisson_wald`).
   - `readonly_probes.py`: обобщённый **config drift** (PG `pg_settings` / Redis `CONFIG GET *` против baseline) с жесткой маскировкой секретов.
   - `signature_matcher.py` + `execution_templates.py`: строгий матч по ранбукам и параметризованные typed-slot / **config-drift rollback** шаблоны через `CommandRiskGuardrail`.
2. **Двухступенчатый локальный классификатор (`ExemplarMemory` kNN + `SRE-Jev` LR):**
   - **Ступень 1 — `ExemplarMemory` (непараметрический kNN, SQLite WAL, `<f4` BLOB, замок `embedding_model`/`dim`):** закрывает **1-shot повторы** (включая EN-перефразы и RU-переводы, где regex промахивается) за **`~0.08 ms` и `$0.00`**, с калиброванным `margin` (`986` кейсов, `0` FP) и блокировкой негативных эталонов.
   - **Ступень 2 — `SRE-Jev` (`v3-scaled-11-conformal`, CPU LR + OOF Platt):** глобальный предохранитель и 3-зонный гейт `FAST_PATH` / `SLOW_PATH` / `SAFE_ABSTAIN` (`0` ложных `FAST_PATH`; честно зафиксировано dilution на 1–2 новых кейсах при `tau_hi=0.99`, поэтому 1-shot перехват вынесен в `ExemplarMemory`).
3. **Опциональный Teacher LLM (`single_turn` | `react`):**
   - Холодный синтез черновиков ранбуков в `data/runbooks_drafts/` (`verified: false`) с учётом `prompt_tokens`, `completion_tokens`, `reasoning_tokens` и эквивалентной стоимости USD.
4. **Человек (HITL) и коннекторы:**
   - FastAPI + Web Ops UI (`/ui`) + Telegram-бот + MCP stdio-сервер + Alertmanager SQLite-очередь + read-only коннекторы Prometheus (`query` + `query_range`), Loki (`query_range` + `query_window` с `sanitize_log()`), Kubernetes.

## 3. Ключевые проверенные результаты

| Область | Бенчмарк | Результат | Отчёт |
|---|---|---|---|
| **Chaos L1 / L2 / L3** | `unseen_v2` (frozen `9a393e6`, `n=6`) | RED L1 **`6/6`**, blast radius `5/5`, covered `3/3`, abstain `3/3` | [INCIDENT_FACTORY_REPORT.md](INCIDENT_FACTORY_REPORT.md) |
| **Config drift & cascade** | `unseen_v3` (frozen `db86fd2`, `n=8`) | RED L1 **`7/8`**, config drift L2 **`4/4`**, cascade **`1/1`**, covered **`3/3`**, abstain **`5/5`** | [INCIDENT_FACTORY_REPORT.md](INCIDENT_FACTORY_REPORT.md) |
| **Reversed zero-error cascade** | `unseen_v4` (frozen `e8f050b`, `n=6`) | RED L1 **`6/6`**, `manifested 6/6`, `rollback 6/6`, unclipped `redis p99=1229.2 ms` | [INCIDENT_FACTORY_REPORT.md](INCIDENT_FACTORY_REPORT.md) |
| **Внешний `RCAEval RE1+RE2`** | Metrics `n=165` (`sum(log1p(z))`) | Было `1/25 (4.0%)` → **`127/165 (77.0%) T1 / 154/165 (93.3%) T3`** | [RCAEVAL_BENCHMARK.md](RCAEVAL_BENCHMARK.md) |
| **+ Traces (Wave 2)** | `RE2-OB+TT` (`n=120`) | **`99/120 (82.5%) T1 / 110/120 (91.7%) T3`** (`RE2-OB rep=2`: `28/30`, `RE2-TT rep=2`: `22/30`) | [RCAEVAL_BENCHMARK.md](RCAEVAL_BENCHMARK.md) |
| **+ Logs, `poisson_wald` (Wave 5)** | Frozen holdout `n=114` (`RE2` + `RE3`) | **`80/114 (70.2%) T1 / 102/114 (89.5%) T3`**, **0 регрессий на всех 5 наборах** (`--with-logs` opt-in); `legacy+novel` на `RE3`: **`42/54 (77.8%) T1 / 54/54 T3`** | [RCAEVAL_BENCHMARK.md](RCAEVAL_BENCHMARK.md) |
| **Live L4 Remediation (Wave 6B + 7)** | Docker `incident_factory` (до `cleanup_fn`) | `--no-llm`: `nginx_413` **`True`**, Track C **`2/2`**, Track B **`3/3`**. С **`deepseek-v4.1-flash`**: Track A `2/4` (`nginx_413` — 3 верные команды, в WSL отсутствовал mount `/etc/nginx`), Track C **`2/2`**, Track B **`3/3`** | [INCIDENT_FACTORY_REPORT.md](INCIDENT_FACTORY_REPORT.md) |
| **Hard Paraphrase & 4-Mode (Wave 7)** | `DEV n=45` + frozen `HOLDOUT n=109` (`strict_rule = 0`) | Teacher `deepseek`: **`45/45` ok**, **`19/45` exact**, **`0` wrong**, `1` **`DESTRUCTIVE_BLOCKED`** (`truncate -s 0 ...`), `$0.057` (`glm`: `$0.137`, `1` таймаут). Holdout: `strict_rule` `0/44`, `LR` `0/44`, **`ExemplarMemory` / 2-stage: `10/44 (22.7%)` при `0.80/0.15`** (`28/44 = 63.6%` на sweep `0.65/0.05`, **`0/65` FP на всех `30/30` точках**, `0.04–0.09 ms`) | `benchmarks/results/step3_teacher_hard_results.json`, `benchmarks/results/two_stage_threshold_sweep.json` |
| **Cost-Cascade & Distillation** | `unseen_v3` (`n=8`, real tokens) | `deepseek-v4.1-flash` `single_turn` (после `9420a20`): L3 **`6/8`** (`covered 3/3`), `0.5×` токенов к `react`; Phase 6b warm strict/signature **`6/6` за `~0.026 s` и `$0.00`**, negative **`0/3`** | [COST_CASCADE_DEEPSEEK_V2_REPORT.md](COST_CASCADE_DEEPSEEK_V2_REPORT.md), [LIVE_DISTILLATION_REPORT.md](LIVE_DISTILLATION_REPORT.md) |
| **Auto-Calibration (A+B)** | SO `n=917` + Docker L4 oracle `3/3` (`n=986`) | `0` FP, `fpr_upper_95 <= 0.0084` (`sim=0.80, margin=0.15`) | `benchmarks/results/unified_calibration_report.json` |

## 4. Честные отрицательные результаты и ограничения

- **`SRE-Jev` LR (на 11 скалярах) сам не открывает `FAST_PATH` на `unseen_v3`:** сработало `0/8` (conformal `tau_hi=0.99`), поэтому экономия в Cost-Cascade не приписывается `SRE-Jev` — её дают ранбук/config-drift/cascade-правила и `ExemplarMemory`.
- **`SRE-Jev v4.2` (PROMOTED — `v4.2_mlp_rerank-fpr2`, `Qwen/Qwen3-Embedding-0.6B-Q` `1024d`, без Ollama, `w_dev=1.0`, `tau=0.96/0.37`, `uses_reranker=true`):** после shootout'а 4 энкодеров (`MiniLM 37/44`, `mpnet 32/44`, `bge-m3 37/44`, **`Qwen3-0.6B-Q 41/44` Unscoped & `35/44 @ 0 FP`**) стек переведён на `Qwen3-0.6B-Q` (единая ONNX-модель на CI и локально; `Instruct:`-префикс только для запросов). Потолок чанкованной ChromaDB вырос **`30/44 → 34/44 → 40/44` (`EN 21/23, RU 19/21`)**; standalone **JSON ReLU-MLP (zero kNN bypass)** пробил **все** гейты на всех 3 порогах (`0.00/0.01/0.02`): **`E2E69 = 32/44` (`EN 16 / RU 16`, `1` FP / `0` wrong-rb)**, `V109 = 33/44, 7/65`, `Adv152 = 0.9459` (`0` HFP/MM), `SO_holdout = 2/625 (0.32%)`. **5-mode Cost-Cascade (`E2E69`, `n=69`):** `strict_rule` `0%` → `v3 LR` `1.4%` → `v4.1 MiniLM` `27.5%` → **`v4.2 Qwen3` `47.8%` deflection / экономии (`$0.0876 → $0.0457`, `14.00 s → 7.79 s`)**. На **`unseen_v3` (`n=8`, cold-start)** впервые сработал `FAST_PATH = 3/8` (`u3_redis_wrongtype` `0.989`, `u3_nginx_504` `0.962`, `u3_nginx_proxy_timeout → nginx_504` `0.964`; непокрытые `pg_lock`, `redis_maxclients`, `cascade` — `SAFE_ABSTAIN`). *(Без reranker: `v4.2_mlp` дал `16/44, 0 FP, V109 16/44 0/65, SO 0/625` @ `0.01` и `27/44` @ `0.02`.)*
- **`SRE-Jev v5.1` (PROMOTED — `v5.1_mlp_rerank-fpr5`, `w_pool=w_dev=w_real=1.0`, unified `cal n=899`, `tau=0.94/0.48`):** чистые плюсы без роста FP — **`Adv152 = 0.9692`** (`+0.0233`, `0` HFP/MM), **`E2E69 = 34/44`** (`EN 17 / RU 17`, `1` FP), **`SO_holdout = 1/625`** (`0.16%`, `u95=0.0071`); trade-off от `tau_hi 0.96 → 0.94` — `V109 = 35/44, 9/65` (`+2 TP / +2 FP`) и `real_test_v2 = 4/18, 1 FP` (`+1 TP / +1 FP`, шум при `n_pos=18`, но **`UNCOVERED = 0/94`, `OOD = 0/108`**), `unseen_v3 = 3/8`. Тюнинг под эти 5 наборов жёстко остановлен. *(На `real_test_v2` `strict_rule` дал `6/18, 15 FP, Prec=0.29`; на `250` ранбуках `v5` держит `UNCOVERED=0/94`, `FPR=0.009–0.018`; слепой аудит `n=50` готов в `blind_audit_50.html`.)*
- **`glm-5.3-flash` хуже подходит как штатный Teacher, чем `deepseek-v4.1-flash`:** ~70% токенов уходят в `reasoning_tokens`, выше задержка и стоимость (`1` таймаут на `single_turn`).
- **Логи в мультимодальной локализации остаются opt-in (`--with-logs` / `MULTIMODAL_LIVE_LOGS_ENABLED=false`):** `poisson_wald` убрал все регрессии на `RE2`, но на кодовых багах `RE3` набрал `29/54 = 53.7%` ниже заданного порога `60%`.
- **Локальная `qwen2.5:3b` не обгоняет детерминированное ядро** (причина перехода на архитектуру Teacher → локальный каскад).
- **Текущие `data/external_eval_cases.json` — курируемые канонические симптомы**, а не независимый внешний бенчмарк (настоящая внешняя проверка — `RCAEval RE1–RE3`).

## 5. Проверка качества и воспроизведение

```bash
ruff check .
pytest -q                              # 300 passed (40 files)
openspec validate --specs --strict     # 42/42 specs valid

# Мультимодальный RCAEval (скачивает в gitignored data/external/rcaeval/)
python scripts/eval_rcaeval.py --dataset RE2-OB --repetition 2 --with-traces --with-logs --log-mode novel

# Живой L4 sandbox (требуется запущенный incident_factory)
python scripts/eval_l4_sandbox.py --no-llm --track all --output-json benchmarks/results/l4_sandbox_wave6b_results.json
```
