# Design: 004-integracao-pipeline-instancias

## Arquivos a Criar / Alterar
- **Alterar:**
  - `src/instance/pipeline.py`: adicionar helpers de leitura de máscaras inteiras para `InstancePrediction` e implementar `run_instance_ensembles`, `run_instance_contribution`, `run_instance_uncertainty`.
  - `src/main.py`: suportar `continue_training`, `evaluate_models`, `evaluate_ensembles`, `ensembles`, `contribution` e `uncertainty` no bloco `task in ("instance", "both")`, mantendo compatibilidade retroativa com `continue_train` e `evaluate`.
  - `specs/capacidades/instance_pipeline/SPEC.md`: atualizar escopo e cenários com as novas funções de pipeline.
- **Criar:**
  - `tests/unit/test_instance_pipeline_integration.py`: cobrir os cenários `WHEN/THEN` com máscaras sintéticas em `tmp_path`.

## Contratos e Schemas
- **Schemas afetados:** nenhum schema JSON precisa ser alterado; as predições convertidas respeitam `schemas/instance_prediction.schema.json` (`scores` em `[0, 1]`, `boxes` com 4 coordenadas `[x1, y1, x2, y2]`, `labels` inteiros).
- **Flags em `config.yaml`:** reutiliza `instance.ensembles` (`methods`, `iou_threshold`, `matching_algorithm`, `min_votes`, `boundary_width`, `reweight_alpha`, `score_threshold`) já existentes em `config.yaml`.

## Riscos e Integridade Científica
- **Data leakage / splits:** `run_instance_ensembles`, `run_instance_contribution` e `run_instance_uncertainty` operam apenas sobre predições salvas do split `test` sem reajustar pesos nem usar GT para seleção de método.
- **Shapes, dtypes e faixas:** máscaras de instância salvas como `int32` (`.npy`) e `uint16` (`.png`); probabilidades/scores sempre clamped/validados em `[0, 1]`.
- **Fronteiras arquiteturais:** `src/instance/` continua sem importar `src/semantic/`.
