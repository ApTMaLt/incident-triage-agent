# `scripts/` Index

Скрипты оставлены в плоской папке ради обратной совместимости импортов в тестах (`from scripts.<name> import ...`), но логически разделены на две группы.

## Операционные утилиты (для прода и пилота)

| Скрипт | Назначение |
| --- | --- |
| `index_runbooks.py` | Индексация `RUNBOOKS_DIR` в ChromaDB (`--clean`, `--whole`, `--symptom-dense`, `--runbooks-dir`) |
| `retrain_jev_3084.py` | Воспроизводимое переобучение `3084d` `SRE-Jev` с `--with-feedback`, `GroupKFold`, `zcol_gate` и dual-gate |
| `shadow_pilot_report.py` | Единый отчёт 7-дневного `JEV_PROFILE=shadow` пилота и проверка `5%` audit-сэмпла против Teacher |
| `demo_closed_loop.py` | Живое сквозное демо цикла (`Loki + Alertmanager → cold → 1-й 👍 FAST_ASSIST → 2-й 👍 FAST_PATH → demote → OOD`) |
| `warmup_model.py` | Прогрев локальной модели Ollama |
| `reset_knowledge_base.py` | Сброс коллекции ChromaDB |

## Бенчмарки, фабрика и R&D-скрипты

- **Итоговые прогоны и абляции:** `eval_instack_e2e_fast_path.py`, `eval_instack_benchmark.py`, `eval_fingerprint_veto_ablation.py`, `eval_verified_fast_path.py`, `eval_verified_fast_path_e2e.py`, `eval_jev_cpu_upgrades.py`, `eval_rcaeval.py`, `eval_l4_sandbox.py`, `eval_cost_cascade.py`, `eval_live_distillation_e2e.py`, `eval_e2e.py`, `run_jev_ablation.py`.
- **Подготовка данных и фабрика:** `run_incident_factory.py`, `run_instack_benchmark.py`, `build_symptom_index_docs.py`, `calibrate_real_incidents.py`, `compute_judge_kappa.py`, `mine_kaggle_to_runbooks.py`.
- **Обучение моделей и Colab T4:** `train_jev.py`, `train_lora_v3_ood_hinge.py`, `rebuild_v10_2_symptom_artifact.py`, `colab_t4_prepare_bundle.py`, `colab_t4_train_jina_s15_lora.py`, `colab_t4_train_lora_v3.py`.
