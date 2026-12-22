# Tasks: 003-scripts-e-schemas

- [x] Verificar `git status` e `git log -n 5 --stat` para checar se `scripts/` e `schemas/` existem no histórico do Git antes de recriá-los
- [x] Restaurar ou criar `schemas/config.schema.json` cobrindo `config.yaml` e o bloco `instance.ensembles`
- [x] Restaurar ou criar `schemas/instance_prediction.schema.json` alinhado a `InstancePrediction` em `src/instance/ensembles/base.py`
- [x] Restaurar ou criar `schemas/ensemble_result.schema.json`
- [x] Restaurar ou criar `scripts/check_architecture.py` (3 schemas, ausência de `src/tests/`, `specs/` apenas com `capacidades/`, bloqueio de imports absolutos e relativos entre `semantic`, `instance` e `shared`)
- [x] Restaurar ou criar `scripts/verify_all.py` (`check_architecture.py`, sintaxe JSON, conformidade de `config.yaml` via `jsonschema`, e `pytest -q tests/unit`, `tests/integration` e `tests/e2e`)
- [x] Executar `python scripts/verify_all.py` e confirmar todos os critérios `WHEN/THEN`
- [x] Mover `changes/003-scripts-e-schemas/` para `changes/archive/` após conclusão
