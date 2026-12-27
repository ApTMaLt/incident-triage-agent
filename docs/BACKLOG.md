# Backlog: SRE-Jev & SLOW_PATH Improvements

## 1. Обучение `SRE-Jev` с `service-dropout` (без подгонки `JEV_CONFIDENCE_THRESHOLD`)

**Проблема:**
На живом E2E-тесте эталонный лог `FATAL: remaining connection slots are reserved for non-replication superuser connections` **без** явного слова `postgresql` в тексте получил `service_match=0.0` и уверенность `0.1444` (ушёл в `SLOW_PATH`), тогда как тот же лог со словом `postgresql` уверенно прошёл честный порог `0.90` (`FAST_JEV`).

**Корневая причина:**
В `scripts/prepare_jev_dataset.py` все позитивные примеры (`pos_train`) формируются с заполненным `service = path.stem.split("_")[0]`. Из-за этого модель видит `service_match=1.0` почти на 100% позитивов (стандартизированный коэффициент `+1.3881`) и штрафует реальные сырые логи, в которых имя сервиса опущено.

**План решения:**
1. В `scripts/prepare_jev_dataset.py` добавить контролируемый `service-dropout` (например, `25–35%` позитивов в train с `service=None`, в первую очередь на примерах, где сигнатура ошибки уникальна и не зависит от имени сервиса).
2. Добавить отдельный срез `pos_no_service_hint` в `data/jev_adversarial_eval.json` (реальные EN/RU логи без имени сервиса).
3. Прогнать `python -m scripts.run_jev_ablation` **при неизменном `threshold=0.90`** и сравнить:
   - рост `fast_path_rate` на `pos_no_service_hint`;
   - отсутствие регрессии по `neg_fpr` и `hard_neg_fpr` (главный риск: если ослабить `service_match` слишком сильно, вырастут ложные `FAST_PATH` на тяжёлых негативах);
   - `brier` и `ece` на `GroupKFold(5)`.
4. Попутно проверить `ServiceDetector` — не заменять ли это более честным детектированием уникальных error-сигнатур из `config/log_parser_rules.json`.

**Критерий готовности:**
- `JEV_CONFIDENCE_THRESHOLD` остаётся `0.90`;
- `neg_fpr == 0.000` и `hard_neg_fpr == 0.000` на `data/jev_adversarial_eval.json`;
- задокументировано сравнение до/после в `docs/SRE_JEV_EXPERIMENT.md`.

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
