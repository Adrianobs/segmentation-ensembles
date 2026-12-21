# Capacidade: `instance_pipeline`

## Escopo
- `src/instance/models.py`: modelos de segmentação de instância (Mask R-CNN com backbones leves).
- `src/instance/pipeline.py`: treino e inferência de instâncias.
- `src/instance/ensembles/`: `base.py` (`InstanceEnsembleStrategy`, `InstancePrediction`), `registry.py` e `noop.py`.

## Regras
- Toda predição de instância segue `schemas/instance_prediction.schema.json`.
- Saída de ensemble segue `schemas/ensemble_result.schema.json`.
- `src/instance/` não pode importar `src/semantic/`.

## Cenários
- **WHEN** a estratégia `noop` recebe uma lista de `InstancePrediction` **THEN** retorna a predição do primeiro modelo preservando `boxes`, `labels`, `scores` e `masks`.
- **WHEN** uma predição tem `score` fora de `[0, 1]` ou box sem 4 coordenadas **THEN** viola `schemas/instance_prediction.schema.json`.
- **WHEN** um módulo em `src/instance/` importa `src/semantic/` (absoluto ou relativo) **THEN** `scripts/check_architecture.py` falha.
