# Backlog: SRE-Jev & SLOW_PATH Improvements

## 1. [DONE — `v2.1-scaled-8-dropout`] Обучение `SRE-Jev` с `service-dropout` (без подгонки `JEV_CONFIDENCE_THRESHOLD`)

**Статус:** Закрыто (Stage 5 в `docs/SRE_JEV_EXPERIMENT.md`). При неизменном `JEV_CONFIDENCE_THRESHOLD=0.90` консервативный dropout (`34` строки) прошёл строгий тройной гейт (`adv_neg_fpr == 0.000`, `adv_hard_neg_fpr == 0.000`, `bench_neg_fpr == 0.000`), снизил вес `service_match` (`+1.3881 → +0.6238`) и поднял `mean_prob` на `pos_no_service_hint` в **2.6×** (`0.216 → 0.561`, `fast: 0/20 → 1/20`). Агрессивный dropout (`179` строк) отклонён гейтом (`adv_neg_fpr = 0.012`, `bench_neg_fpr = 0.125`).

**Следующий структурный шаг (если понадобится ещё выше `fast_path_rate` без имени сервиса):** разделить бинарный `service_match` на два ортогональных признака: `service_unknown` (`detected_service is None`) и `service_mismatch` (`detected_service != runbook_service`).

---

## 2. Убрать anchor bias от pre-fetched RAG-кандидата на `SLOW_PATH` (OOD → `Сервис: docker`)

**Проблема:**
На живом E2E-прогоне `qwen2.5-devops:7b` получила OOD-вопрос *«How do I bake a chocolate cake with strawberries?»*.
Модель корректно отказалась от ранбука (`runbook_relevant=False`), **но**:
1. на первом ходе ReAct всё равно дёрнула `check_service_health(service_name='docker')` (`17.8 с` впустую);
2. в финальном отчёте указала `Сервис: docker` вместо `unknown`.

**Корневая причина:**
В `src/agent/orchestrator.py` блок `Pre-fetched runbook candidate from raw log (...)` подмешивается в `messages[1]["content"]` на `SLOW_PATH` **всегда**, даже если у кандидата нет совпадения по сервису (`initial_service_match=False`) и низкий `bm25_hit` / `dense_sim`. Небольшая 7B-модель цепляется за имя сервиса из этого якоря.

**Сравнение вариантов фикса:**

| Вариант | Как работает | Плюсы | Минусы / риски |
|---|---|---|---|
| **A. Условный pre-fetch** *(рекомендуемый основной фикс)* | Подмешивать `Pre-fetched runbook candidate` на `SLOW_PATH` **только** когда есть минимальное основание (например, `initial_service_match` ИЛИ `bm25_hit >= 0.5` ИЛИ уверенность `SRE-Jev` выше нижней отсечки, выбранной по CV, а не на глаз). | Убирает якорь на явном OOD и экономит лишний tool-call (`~15–20 с`). | Нужно аккуратно проверить на `core20` / кейсе #2 (Kafka), чтобы не потерять ускорение `130s → 36s` на настоящих инцидентах. |
| **B. Детерминированная защита в `ReportBuilder`** *(быстрая страховка)* | Если `runbook_relevant=False` **и** `detect_target_service(raw_log) is None`, нормализовать `service_name` в отчёте к `"unknown"`. | Дёшево, 100% предсказуемо, сразу убирает галлюцинацию `Сервис: docker` в UI/Telegram. | Не предотвращает лишний вызов `check_service_health` внутри ReAct-цикла. |
| **C. Ранний OOD fast-reject без LLM** | Если `bm25_hit == 0`, `service_match == 0`, `has_fatal == 0`, `has_exc == 0` и `jev_confidence` очень низок — сразу возвращать `runbook_relevant=False` без вызова LLM. | Экономит `~40 с` GPU на мусорных/не-SRE вопросах. | Высокий риск отсечь редкий RU-инцидент без знакомых токенов; требует отдельного замера recall на негативах/позитивах. |

**Рекомендуемый порядок:**
1. Внедрить **B** (безопасная 3-строчная нормализация в `src/agent/report_builder.py` + юнит-тест).
2. Проверить **A** на наборе: `core20` + 5 OOD-кейсов (EN+RU) и измерить, сколько раз уходит лишний `check_service_health` и сохраняется ли `HIT` на кейсе #2 (`Kafka`).
3. **C** не включать без отдельного замера на реальных прод-логах.
