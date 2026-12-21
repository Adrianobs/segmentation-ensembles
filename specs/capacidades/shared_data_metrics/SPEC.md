# Capacidade: `shared_data_metrics`

## Escopo
- `src/shared/datasets.py`, `io_utils.py`, `metrics_semantic.py`, `metrics_instance.py`, `evaluator.py`, `visualization.py`.

## Regras
- Proibido *data leakage* entre treino, validação e teste.
- Splits por paciente devem ser preservados quando disponíveis.
- `src/shared/` não pode importar `src/semantic/` nem `src/instance/`.

## Cenários
- **WHEN** splits são criados a partir de metadados com identificador de paciente **THEN** nenhum paciente aparece simultaneamente em treino e teste/validação.
- **WHEN** métricas semânticas ou de instância são calculadas sobre máscaras idênticas **THEN** Dice e IoU retornam `1.0`.
- **WHEN** um módulo em `src/shared/` importa `src/semantic/` ou `src/instance/` **THEN** `scripts/check_architecture.py` falha.
