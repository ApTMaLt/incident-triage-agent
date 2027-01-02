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
2. **Главная идея проекта — `SRE-Jev` (двухслойный калиброванный System-1 роутер перед LLM):**
   - **Зачем:** на реальных инцидентах `strict_rule` ошибается в **71% срабатываний** (`6 TP / 15 FP` на `Real240`) и молчит на перефразах (`0/44` на `E2E69`). `SRE-Jev` ставит калиброванный локальный «фейсконтроль» между RAG и дорогой LLM: **`FAST_PATH`** (`$0.00`, `<0.1 s` при `p >= tau_hi` + согласие ретривера), **`SAFE_ABSTAIN`** (жёсткий блок при `service_mismatch == 1` или `p <= tau_lo`), **`SLOW_PATH`** (LLM / Teacher для новых и пограничных кейсов).
   - **Слой 1 — `ExemplarMemory` (непараметрический 1-shot kNN, SQLite WAL, `<f4` BLOB, замок `embedding_model`/`dim`):** ловит подтверждённые повторы / переводы с 1-го раза за **`~0.08 ms`** с проверкой `best_pos_source == top_source` и блокировкой негативами.
   - **Слой 2 — параметрический `SRE-Jev` (холодный `(0,0,0)` вход без `exemplar_*`, ноль `train/serve skew`):** свёрнутая линейная модель поверх **семантического взаимодействия пары `[q, q * d, |q - d|, x12]` (`3,084` признака, JSON `107.2 KB` для `v7.1_prod` / `254.3 KB` для `v10.2`, `0 ms MiniLM`)** с Platt- и конформной калибровкой. Дефолт в git — **`v7.1_prod`** (`router_model.json`, `tau=0.93`); актуальный opt-in — **`v10.2 + LoRA v1`** (`router_model_v9_lora.json`, `tau=0.73`, `Symptom-Only dense + Full-text BM25 + z_col`, `FAST_PATH = 31/88 (35.2%)`, `FAST_ASSIST = 46/88 (52.3%)`, `SO_608_clean: 1/608 = 0.16%`, `wrb=0`; веса в [Release `v4.0.0`](https://github.com/ApTMaLt/incident-triage-agent/releases/tag/v4.0.0)).
   - **Цикл дообучения (`ExemplarMemory` → `SRE-Jev` → `LoRA`):** `ExemplarMemory` учится **непрерывно (`0 s`)** на каждом `👍` (повторы/переводы); **`SRE-Jev` («судья»)** переобучается каждые **`+50–100` `👍`/`👎`** (`~20 s` на CPU, без GPU) с перекалибровкой `tau_hi/tau_lo` на свежем хронологическом `cal`; **`LoRA` («глаза» энкодера)** дообучается на **`+300–500` реальных инцидентах** (`~12 min` на GPU), когда `SRE-Jev` упирается в потолок замороженного энкодера. Подтверждено экспериментально (Stages 16–22): `+300` трудных кейсов (`al_v8`) в `SRE-Jev` без LoRA дали плато (`Real240 PR: 0.682 → 0.698`, `R6 PR: 0.800 → 0.798`), тогда как **`18 MB LoRA v1`** (`v10.1` на гибридном `sum_rrf`) подняла тот же роутер до **`Real240 PR: 0.833 (+0.151)`**, **`R6: 15/70 → 22/70 (1 FP)`**, **`RU top-1: 19/21 → 21/21`** и снизила косинус sibling-ранбуков `0.384 → 0.054`.
3. **Опциональный Teacher LLM (`single_turn` | `react`):**
   - Холодный синтез черновиков ранбуков в `data/runbooks_drafts/` (`verified: false`) с учётом `prompt_tokens`, `completion_tokens`, `reasoning_tokens` и эквивалентной стоимости USD.
4. **Человек (HITL) и коннекторы:**
   - FastAPI + Web Ops UI (`/ui`) + Telegram-бот + MCP stdio-сервер + Alertmanager SQLite-очередь + read-only коннекторы Prometheus (`query` + `query_range`), Loki (`query_range` + `query_window` с `sanitize_log()`), Jaeger/Tempo (`TraceClient`), Kubernetes; опциональный HA-оверлей `Postgres + pgvector` (`docker-compose.ha.yml`).

## 3. Ключевые проверенные результаты

| Область | Бенчмарк | Результат | Отчёт |
|---|---|---|---|
| **Chaos L1 / L2 / L3** | `unseen_v2` (frozen `9a393e6`, `n=6`) | RED L1 **`6/6`**, blast radius `5/5`, covered `3/3`, abstain `3/3` | [INCIDENT_FACTORY_REPORT.md](research/INCIDENT_FACTORY_REPORT.md) |
| **Config drift & cascade** | `unseen_v3` (frozen `db86fd2`, `n=8`) | RED L1 **`7/8`**, config drift L2 **`4/4`**, cascade **`1/1`**, covered **`3/3`**, abstain **`5/5`** | [INCIDENT_FACTORY_REPORT.md](research/INCIDENT_FACTORY_REPORT.md) |
| **Reversed zero-error cascade** | `unseen_v4` (frozen `e8f050b`, `n=6`) | RED L1 **`6/6`**, `manifested 6/6`, `rollback 6/6`, unclipped `redis p99=1229.2 ms` | [INCIDENT_FACTORY_REPORT.md](research/INCIDENT_FACTORY_REPORT.md) |
| **Внешний `RCAEval RE1+RE2`** | Metrics `n=165` (`sum(log1p(z))`) | Было `1/25 (4.0%)` → **`127/165 (77.0%) T1 / 154/165 (93.3%) T3`** | [RCAEVAL_BENCHMARK.md](research/RCAEVAL_BENCHMARK.md) |
| **+ Traces (Wave 2)** | `RE2-OB+TT` (`n=120`) | **`99/120 (82.5%) T1 / 110/120 (91.7%) T3`** (`RE2-OB rep=2`: `28/30`, `RE2-TT rep=2`: `22/30`) | [RCAEVAL_BENCHMARK.md](research/RCAEVAL_BENCHMARK.md) |
| **+ Logs, `poisson_wald` (Wave 5)** | Frozen holdout `n=114` (`RE2` + `RE3`) | **`80/114 (70.2%) T1 / 102/114 (89.5%) T3`**, **0 регрессий на всех 5 наборах** (`--with-logs` opt-in); `legacy+novel` на `RE3`: **`42/54 (77.8%) T1 / 54/54 T3`** | [RCAEVAL_BENCHMARK.md](research/RCAEVAL_BENCHMARK.md) |
| **Live L4 Remediation (Wave 6B + 7)** | Docker `incident_factory` (до `cleanup_fn`) | `--no-llm`: `nginx_413` **`True`**, Track C **`2/2`**, Track B **`3/3`**. С **`deepseek-v4.1-flash`**: Track A `2/4` (`nginx_413` — 3 верные команды, в WSL отсутствовал mount `/etc/nginx`), Track C **`2/2`**, Track B **`3/3`** | [INCIDENT_FACTORY_REPORT.md](research/INCIDENT_FACTORY_REPORT.md) |
| **Hard Paraphrase & 4-Mode (Wave 7)** | `DEV n=45` + frozen `HOLDOUT n=109` (`strict_rule = 0`) | Teacher `deepseek`: **`45/45` ok**, **`19/45` exact**, **`0` wrong**, `1` **`DESTRUCTIVE_BLOCKED`** (`truncate -s 0 ...`), `$0.057` (`glm`: `$0.137`, `1` таймаут). Holdout: `strict_rule` `0/44`, `LR` `0/44`, **`ExemplarMemory` / 2-stage: `10/44 (22.7%)` при `0.80/0.15`** (`28/44 = 63.6%` на sweep `0.65/0.05`, **`0/65` FP на всех `30/30` точках**, `0.04–0.09 ms`) | `benchmarks/results/step3_teacher_hard_results.json`, `benchmarks/results/two_stage_threshold_sweep.json` |
| **Cost-Cascade & Distillation** | `unseen_v3` (`n=8`, real tokens) | `deepseek-v4.1-flash` `single_turn` (после `9420a20`): L3 **`6/8`** (`covered 3/3`), `0.5×` токенов к `react`; Phase 6b warm strict/signature **`6/6` за `~0.026 s` и `$0.00`**, negative **`0/3`** | [COST_CASCADE_DEEPSEEK_V2_REPORT.md](research/COST_CASCADE_DEEPSEEK_V2_REPORT.md), [LIVE_DISTILLATION_REPORT.md](research/LIVE_DISTILLATION_REPORT.md) |
| **Auto-Calibration (A+B)** | SO `n=917` + Docker L4 oracle `3/3` (`n=986`) | `0` FP, `fpr_upper_95 <= 0.0084` *(историч. `sim=0.80, margin=0.15`; тек. прод-дефолт `0.90`)* | `benchmarks/results/unified_calibration_report.json` |

## 4. Честные отрицательные результаты и ограничения

- **`SRE-Jev` LR (на 11 скалярах) сам не открывает `FAST_PATH` на `unseen_v3`:** сработало `0/8` (conformal `tau_hi=0.99`), поэтому экономия в Cost-Cascade не приписывается `SRE-Jev` — её дают ранбук/config-drift/cascade-правила и `ExemplarMemory`.
- **`SRE-Jev v4.2` (PROMOTED — `v4.2_mlp_rerank-fpr2`, `Qwen/Qwen3-Embedding-0.6B-Q` `1024d`, без Ollama, `w_dev=1.0`, `tau=0.96/0.37`, `uses_reranker=true`):** после shootout'а 4 энкодеров (`MiniLM 37/44`, `mpnet 32/44`, `bge-m3 37/44`, **`Qwen3-0.6B-Q 41/44` Unscoped & `35/44 @ 0 FP`**) стек переведён на `Qwen3-0.6B-Q` (единая ONNX-модель на CI и локально; `Instruct:`-префикс только для запросов). Потолок чанкованной ChromaDB вырос **`30/44 → 34/44 → 40/44` (`EN 21/23, RU 19/21`)**; standalone **JSON ReLU-MLP (zero kNN bypass)** пробил **все** гейты на всех 3 порогах (`0.00/0.01/0.02`): **`E2E69 = 32/44` (`EN 16 / RU 16`, `1` FP / `0` wrong-rb)**, `V109 = 33/44, 7/65`, `Adv152 = 0.9459` (`0` HFP/MM), `SO_holdout = 2/625 (0.32%)`. **5-mode Cost-Cascade (`E2E69`, `n=69`):** `strict_rule` `0%` → `v3 LR` `1.4%` → `v4.1 MiniLM` `27.5%` → **`v4.2 Qwen3` `47.8%` deflection / экономии (`$0.0876 → $0.0457`, `14.00 s → 7.79 s`)**. На **`unseen_v3` (`n=8`, cold-start)** впервые сработал `FAST_PATH = 3/8` (`u3_redis_wrongtype` `0.989`, `u3_nginx_504` `0.962`, `u3_nginx_proxy_timeout → nginx_504` `0.964`; непокрытые `pg_lock`, `redis_maxclients`, `cascade` — `SAFE_ABSTAIN`). *(Без reranker: `v4.2_mlp` дал `16/44, 0 FP, V109 16/44 0/65, SO 0/625` @ `0.01` и `27/44` @ `0.02`.)*
- **`SRE-Jev v5.1` → `v2.3.0` postmortem (`train/serve skew`):** аудит `Real240` (`train+cal <= 2019` → `2019–2026`, `n=240`) поймал shortcut на `exemplar_*` (`ex_pos=0.50, ex_neg=0.0 → p=0.942`, **`52/222` FP**). `AgentOrchestrator._try_fast_path()` переведён на холодный `(0,0,0)` вход в MLP + отдельный слой `ExemplarMemory` kNN (`Real240 pos_only: 52/222 → 3/222 FP`; `pos+neg: 0/18 → 3/18, 0 FP`).
- **`SRE-Jev v7.1` (DEFAULT в git, `data/jev_models/router_model.json`, `107.2 KB`, `0 ms MiniLM`):** алгебраически свёрнутый 2-логитный `meta-LR` (`s12 + full_q_no_rr`, `3,084` веса, `tau=0.93`, `0` регрессий на чистом клоне / CI / Docker): `R6 = 15/70, 1 FP (PR=0.800)`, `Real240 = 4/18, 0 FP (PR=0.682)`, `SO_625 = 3/625 (0.48%)`, `E2E69 = 17/44 (PR=0.973)`, `Adv152 = 46/66, 0 FP (PR=0.996)`. Active Learning (`v8`, `+300` пограничных кейсов) на замороженном энкодере упёрся в потолок и сдвинул `tau_hi` вниз (`v7.1_prod` оставлен).
- **Актуальный opt-in — `SRE-Jev v10.2 + LoRA v1` (`data/jev_models/router_model_v9_lora.json`, `v10_2_lora_v1_sym_dense_full_bm25_zcol@0.020`, `254.3 KB`, `tau=0.73`, `model_fp16.onnx`):** поверх исправленной `v10.1` (`50/132`, гибридный `sum_rrf`, `Real240 PR=0.833`, `R6: 22/70, 1 FP`, `SO_608_clean: 2/608 = 0.33%`) переход на `Symptom-Only dense + Full-text BM25 + z_col` (Stage 23, `0 ms` CPU) дал **`FAST_PATH = 31/88 (35.2%)`** (`r240 3/18 FP=0/222`, `rv6 28/70 FP=1/88`, `SO_608_clean: 1/608 = 0.16%`, `wrb=0`) и **`FAST_ASSIST = 46/88 (52.3%)`** (`SO_608_clean: 1/608 = 0.16%`). На Colab T4 **`LoRA v3` отклонён** (регрессия `RU T1`), **`Jina LoRA v2 full36`** оставлена строго opt-in для `FAST_ASSIST` (`53–67%`, `817.9 MB`). В живом Docker-контуре после **PR #10** (`48` сбалансированных эпизодов `TEST`, `raw+json`, `18` эталонов, `VerificationProbeGate`): **`CLEAN_L1 FAST_PATH = 28/34 (82.4%)`, `FAST_PATH+ASSIST = 32/34 (94.1%)`, `WRB = 0`, `OOD_FP = 0/14`, `p50 = 1.84 s`**. Дефолт в git оставлен **`v7.1_prod` (`router_model.json`)**.
- **Честный срез по обученным ранбукам (`132` кейса с реальным ранбуком, `91/100` в `train`, `wrong_rb_fp = 0` везде):**
  - **Сводно по `132` покрытым кейсам:** `strict_rule` поймал **`43/132` (`32.6%`) и ошибся `38` раз** (`47%` ответов ложные); **`v9 @ 0.74`** *(до чистки `so_cal`)* поймал **`49/132` (`37.1%`, `2` ошибки)**; **`v10.1 @ 0.73`** *(после чистки `so_cal` и фикса гибридного `sum_rrf`)* поймал **`50/132` (`37.9%`, `2` ошибки, `SO_608_clean = 2/608 = 0.33%`, `SO_625_legacy = 6/625 = 0.96%`, `0` чужих ранбуков)**.
  - **Бутылочное горлышко (`83` пропуска из `132` на `v9 @ 0.74`):** **`44` (`33.3%`)** — `p < 0.50` (нехватка реальных примеров / шумные формулировки); **`27` (`20.5%`)** — `0.50 <= p < 0.74` (цена безопасности `SO_625 <= 1%`); **`9` (`6.8%`)** — промах ретривера; **`3` (`2.3%`)** — кросс-слойный `service_mismatch` (`mongodb`/`linux` в `k8s`, `docker` при запуске `redis`); **`0`** — `agreement_gate`.
  - `Real240` (`222/240` без ранбука; из `18`: `17 seen`, `7 real SO`, `1 zero-shot`): `v10.1 @ 0.73` = **`5/18, 0 FP`** (`100%` Prec) vs `strict_rule = 7/18, 14 FP` (`6/18, 15 FP` на чанках).
  - `real_v6_test` (`70/70 seen`, `48 real SO`): `v9 @ 0.74` = `23/70, 1 FP`, **`v10.1 @ 0.73` = `22/70, 1 FP` (`95.7%` Prec)** vs `strict_rule = 36/70, 24 FP` (`60.0%`).
  - `E2E69` (`44/44 seen`, `34 real SO`): `v9 @ 0.74` = `21/44`, **`v10.1 @ 0.73` = `23/44` (`52.3%`, `1 FP`, `0` wrb)** vs `strict_rule = 0/44` (`0%`).
- **Независимый слепой кросс-модельный аудит судьи (`Gemini` vs `deepseek-v4.1-flash`, `n=100`, НЕ ручная разметка человеком):** 4-class **`κ = 0.750`** (`82%`), binary **`κ = 0.866`** (`94%`, Almost Perfect), `DeepSeek Prec/Rec = 0.939 / 0.886`, совпадение ID ранбука **`31/31` (`100%`)**, `6` бинарных расхождений на 100 кейсов (`benchmarks/results/judge_cross_model_audit_n100.json`).
- **Архитектурный вывод про правила:** жёсткий `strict_rule` как *отдельный роутер* не нужен — его сигналы (`bm25_hit`, `service_match`, `has_fatal_keyword`, `has_exception_token`) полезны только как **признаки внутри `SRE-Jev`**. Навсегда остаются только **safety- и telemetry-правила** (`CommandRiskGuardrail`, `service_mismatch → SAFE_ABSTAIN`, `LogSanitizer`, `RED/USE` / `config_drift`). При реальном внедрении `300–500` своих инцидентов с `👍`/`👎` (один стек и формат логов) быстро закроют разрыв recall для `LoRA v2`.
- **`glm-5.3-flash` хуже подходит как штатный Teacher, чем `deepseek-v4.1-flash`:** ~70% токенов уходят в `reasoning_tokens`, выше задержка и стоимость (`1` таймаут на `single_turn`).
- **Логи в мультимодальной локализации остаются opt-in (`--with-logs` / `MULTIMODAL_LIVE_LOGS_ENABLED=false`):** `poisson_wald` убрал все регрессии на `RE2`, но на кодовых багах `RE3` набрал `29/54 = 53.7%` ниже заданного порога `60%`.
- **Локальная `qwen2.5:3b` не обгоняет детерминированное ядро** (причина перехода на архитектуру Teacher → локальный каскад).
- **Текущие `data/external_eval_cases.json` — курируемые канонические симптомы**, а не независимый внешний бенчмарк (настоящая внешняя проверка — `RCAEval RE1–RE3`).

## 5. Проверка качества и воспроизведение

```bash
ruff check .
pytest -q                              # 428 passed, 4 skipped (56 files)

# Мультимодальный RCAEval (скачивает в gitignored data/external/rcaeval/)
python scripts/eval_rcaeval.py --dataset RE2-OB --repetition 2 --with-traces --with-logs --log-mode novel

# Живой L4 sandbox (требуется запущенный incident_factory)
python scripts/eval_l4_sandbox.py --no-llm --track all --output-json benchmarks/results/l4_sandbox_wave6b_results.json
```
