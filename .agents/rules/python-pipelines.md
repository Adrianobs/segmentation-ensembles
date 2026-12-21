---
trigger: model_decision
description: "Aplicar ao editar scripts, testes ou configurações dentro de pipelines_segmentacao/"
---
# Regras de Pipelines Python
- Arquitetura modular em `pipelines_segmentacao/src/`: `config.py` e `main.py` na raiz de `src/`, `semantic/` (modelos, pipelines e ensembles), `instance/` (Mask R-CNN), `shared/` (datasets, IO, métricas e visualização) e `reporting/` (relatórios HTML).
- Consulte `pipelines_segmentacao/specs/` apenas sob demanda: `01` para config, `02` para semântico/ensembles, `03` para Mask R-CNN, `04` para avaliação e `05` para testes.
- Rode testes unitários com `pytest pipelines_segmentacao/src/tests/`.
