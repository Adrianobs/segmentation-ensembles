# Design: 001-reestruturacao-base

## Estrutura Final
- `specs/capacidades/{core_config,shared_data_metrics,semantic_pipeline,instance_pipeline,reporting}/SPEC.md`
- `changes/{_template,archive/001-reestruturacao-base}/`
- `schemas/{config,instance_prediction,ensemble_result}.schema.json`
- `src/semantic/ensembles/{__init__,registry,core}.py` (com retrocompatibilidade para `from src.semantic.ensembles import fuse_probabilities, compute_uncertainty_maps`)
- `src/instance/ensembles/{__init__,base,registry,noop}.py`
- `tests/{unit,integration,e2e}/`
- `scripts/{check_architecture,verify_all}.py`
- `docs/ARCHITECTURE.md`
