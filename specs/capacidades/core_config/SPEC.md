# Capacidade: `core_config`

## Escopo
- Carregamento centralizado de configuração (`src/config.py` + `config.yaml`).
- CLI unificada (`src/main.py`) com resolução de `--dataset`, `--ops` e `--models`.
- Contratos formais em `schemas/` (`config.schema.json`, `instance_prediction.schema.json`, `ensemble_result.schema.json`).
- Padrão **Registry / Plugin** leve para modelos e estratégias de ensemble.

## Regras
- Toda nova estratégia ou modelo deve poder ser ativado/desativado via `config.yaml`.
- Nenhuma lógica de domínio deve vazar para `src/config.py`.

## Cenários
- **WHEN** `config.yaml` é validado contra `schemas/config.schema.json` com campos obrigatórios presentes **THEN** a validação passa sem erros.
- **WHEN** um campo obrigatório de `config.yaml` (ex.: `seed`, `dataset`, `ops`) está ausente ou inválido **THEN** o carregamento/validação falha explicitamente.
- **WHEN** uma nova estratégia é registrada via decorator no `registry.py` **THEN** ela pode ser ativada ou desativada via `config.yaml` sem alterar `src/config.py`.
