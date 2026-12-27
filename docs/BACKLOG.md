# Backlog: SRE-Jev & SLOW_PATH Improvements

## 1. [DONE — Stage 5 & Stage 6] `service-dropout`, `service_mismatch` split & 3-zone `SAFE_ABSTAIN`

**Статус:** Закрыто (`v2.1-scaled-8-dropout` в `data/jev_models/router_model.json`, архитектура `v3` в `src/jev/{features,arbiter,trainer}.py` и `docs/SRE_JEV_EXPERIMENT.md`).
- Консервативный `service-dropout` (`34` строки) прошёл строгий тройной гейт (`0.000` FPR) и поднял `mean_prob` на `pos_no_service_hint` в **2.6×** (`0.216 → 0.561`).
- В Stage 6 исправлены BM25-only cosine backfill (`src/rag/retriever.py`), добавлен универсальный `strip_transport_wrappers()` (`src/agent/tools/log_parser.py`), разделены `service_unknown` (`0/0`) и `service_mismatch` (`0/1`) на 11 признаков и внедрён 3-зонный safety net (`FAST_PATH`, `SLOW_PATH`, `SAFE_ABSTAIN`).
- На живой фабрике (`n=22`) инверсия ранжирования устранена (`0.613–0.905` vs `0.000–0.014`), первый живой **`FAST_PATH`** (`nginx_413` на замороженном `unseen_v2`, `0` ложных), **`SAFE_ABSTAIN`** заблокировал `9/22` несовпадающих по сервису матчей.
- Открытый шаг: дожать продвижение `v3-scaled-11-conformal` через структурные same-service sibling-негативы (без ослабления гейта `0.000`) и проверить цикл replay дообучения.

---

## 2. [PARTIALLY DONE] Anchor bias от pre-fetched RAG-кандидата на `SLOW_PATH`

**Проблема:** На ранних E2E-прогонах 7B-модель цеплялась за pre-fetched кандидата при несовпадении сервиса.

**Что уже закрыто:**
- В `src/agent/orchestrator.py` при вердикте `SAFE_ABSTAIN` (`service_mismatch >= 0.5` или `confidence <= tau_lo`) pre-fetch на `SLOW_PATH` полностью пропускается.
- В `src/agent/report_builder.py` / `telemetry_localizer.py` авторитетная локализация определяется по RED-телеметрии и read-only пробам.

**Что осталось проверить:**
- Отдельный прогон `core20` + 5 EN/RU OOD-кейсов после внедрения `SAFE_ABSTAIN`, чтобы измерить экономию лишних `check_service_health` и сохранение `HIT` на кейсе `Kafka`.

---

## 3. Открытые пункты по оценке и песочнице

- **Честный L4 (Track A):** привязать распознанные безопасные команды ранбуков к контейнерам `factory-*` через отдельный адаптер внутри `scripts/eval_l4_sandbox.py` (не трогая `CommandRiskGuardrail` и Track B).
- **Stage 2 `retry_masked_degradation`:** устранить гонку `HTTP 500` при инъекции токсика в `scripts/run_factory_v2.py`.
- **Внешний независимый бенчмарк:** прогнать пайплайн без изменения ранбуков и порогов на внешнем наборе (Loghub/постмортемы) и зафиксировать честный отчёт в `docs/EXTERNAL_EVAL_REPORT.md`.
