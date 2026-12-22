# Tasks: 002-ensembles-instancias-bagging-boosting

- [x] Implementar contratos e utilitários compartilhados em `src/instance/ensembles/` (`base.py`, `registry.py`, `matching.py`, `features.py`)
- [x] Implementar estratégias de *bagging* em `src/instance/ensembles/bagging/` (`baseline_mean.py`, `softmax_gate.py`, `boundary_aware.py`)
- [x] Implementar estratégias de *boosting* em `src/instance/ensembles/boosting/` (`meta_boosting_scorer.py`, `hard_example_reweight.py`)
- [x] Atualizar `src/instance/ensembles/__init__.py` e `config.yaml` com feature flags e hiperparâmetros (`schemas/config.schema.json` ausente no repositório)
- [x] Criar testes unitários em CPU com predições sintéticas em `tests/unit/` cobrindo:
  - [x] Registro, factory e desregistro no `registry`
  - [x] Matching por IoU de box/máscara (guloso e Húngaro)
  - [x] Extração de features tabulares (`features.py`)
  - [x] Os 3 métodos de *bagging* (`baseline_mean`, `softmax_gate`, `boundary_aware`)
  - [x] O meta-booster tabular (`HistGradientBoostingClassifier`) e o gerador de pesos (`hard_example_reweight`)
- [x] Atualizar `specs/capacidades/instance_pipeline/SPEC.md`
- [x] Executar validação (`pytest tests/unit/ -v`: 25 passed; `scripts/verify_all.py` ausente no repositório)
- [x] Mover pasta para `changes/archive/002-ensembles-instancias-bagging-boosting/`
