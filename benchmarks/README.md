# Benchmark Results (`main`)

В ветке `main` оставлены только **4** файла, нужные для тестов и итоговой сверки:
- `hard_paraphrase_dev.jsonl` и `hard_paraphrase_holdout.jsonl` — используются в `tests/test_hard_paraphrase_suite.py`;
- `jev_v10_showdown.json` — итоговое сравнение `LoRA v1` vs `LoRA v2` и `SO_625_legacy` vs `SO_608_clean` (`v4.1.0`);
- `judge_cross_model_audit_n100.json` — независимый слепой кросс-модельный аудит судьи (`Gemini` vs `deepseek-v4.1-flash`, `n=100`, binary `κ = 0.866`).

Весь полный R&D-архив (**58** исследовательских скриптов в `scripts/research/`, **124** JSON/JSONL-артефакта всех волн `v1 → v10`, Colab-ноутбук `notebooks/train_qwen3_lora_colab.ipynb`) сохранён в отдельной ветке:

- **GitHub:** https://github.com/ApTMaLt/incident-triage-agent/tree/research/archive
- **Локально:** `git checkout research/archive`

Итоговые отчёты и история экспериментов остаются в [docs/SRE_JEV_EXPERIMENT.md](../docs/SRE_JEV_EXPERIMENT.md).
