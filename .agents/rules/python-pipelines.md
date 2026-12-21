---
trigger: model_decision
description: "Aplicar ao editar scripts, testes ou configurações em src/ ou tests/"
---
# Regras de Pipelines Python
- Arquitetura em `src/`: `config.py` e `main.py` na raiz; `semantic/` (modelos, pipelines e ensembles), `instance/` (Mask R-CNN e ensembles), `shared/` (datasets, I/O, métricas e avaliação) e `reporting/` (relatórios HTML).
- Consulte `specs/capacidades/<dominio>/SPEC.md` sob demanda (`core_config`, `shared_data_metrics`, `semantic_pipeline`, `instance_pipeline`, `reporting`).
- Respeite as fronteiras validadas por `python scripts/check_architecture.py` e execute `python scripts/verify_all.py`.
