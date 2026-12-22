# Capacidade: `instance_pipeline`

## Escopo
- `src/instance/models.py`: modelos de segmentação de instância (Mask R-CNN com backbones leves).
- `src/instance/pipeline.py`: treino, inferência, ensembles (`run_instance_ensembles`), contribuição (`run_instance_contribution`) e incerteza (`run_instance_uncertainty`) de instâncias.
- `src/instance/ensembles/`:
  - `base.py`: `InstanceEnsembleStrategy` (`fit`, `predict`, `fuse`) e `InstancePrediction` (validação e `to_dict()`).
  - `registry.py`: `@register_instance_ensemble`, `unregister_instance_ensemble`, `get_instance_ensemble`, `build_instance_ensemble` e `list_instance_ensembles`.
  - `matching.py`: `box_iou`, `mask_iou`, `pairwise_iou_matrix`, `match_instances` (guloso e Húngaro com fallback), `normalize_model_preds` e `cluster_predictions`.
  - `features.py`: `compute_boundary_band`, `mask_entropy`, `extract_cluster_features` e `features_to_vector`.
  - `noop.py`: estratégia stub padrão (`noop`).
  - `bagging/`:
    - `baseline_mean.py` (`instance_baseline_mean`)
    - `softmax_gate.py` (`instance_softmax_gate`)
    - `boundary_aware.py` (`instance_boundary_aware_fusion`)
  - `boosting/`:
    - `meta_boosting_scorer.py` (`instance_meta_boosting_scorer`)
    - `hard_example_reweight.py` (`instance_hard_example_reweight`)

## Como Adicionar ou Remover uma Estratégia (3 Passos)
1. **Criar (ou apagar) o arquivo** em `src/instance/ensembles/bagging/` ou `src/instance/ensembles/boosting/` herdando de `InstanceEnsembleStrategy`.
2. **Registrar (ou remover) o decorator** `@register_instance_ensemble("nome_da_estrategia")` e sua importação no `__init__.py` do subpacote.
3. **Ligar/desligar a flag** correspondente em `instance.ensembles.methods` no `config.yaml` (sem alterar os demais plugins).

## Regras
- Toda predição de instância segue `schemas/instance_prediction.schema.json`.
- Saída de ensemble segue `schemas/ensemble_result.schema.json`.
- `src/instance/` não pode importar `src/semantic/`.

## Cenários
- **WHEN** a estratégia `noop` recebe uma lista de `InstancePrediction` **THEN** retorna a predição do primeiro modelo preservando `boxes`, `labels`, `scores` e `masks`.
- **WHEN** uma predição tem `score` fora de `[0, 1]` ou box sem 4 coordenadas **THEN** viola `schemas/instance_prediction.schema.json`.
- **WHEN** um módulo em `src/instance/` importa `src/semantic/` (absoluto ou relativo) **THEN** `scripts/check_architecture.py` falha.
- **WHEN** `run_instance_ensembles` é executado com ≥ 2 modelos e métodos habilitados em `config.yaml` **THEN** salva máscaras `int32` (`.npy`) e `uint16` (`.png`) em `instance_outputs/<dataset>/<resolution>/ensembles/<method>/<split>/instance_masks/`, ajustando (`fit()`) estratégias treináveis exclusivamente no split `val`.
- **WHEN** `run_instance_contribution` ou `run_instance_uncertainty` são executados com ≥ 2 modelos **THEN** usam exclusivamente o split `test` e gravam `instance_contribution.csv` e `instance_uncertainty.csv` em `analysis_dir`.
