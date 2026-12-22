# Proposal: 003-scripts-e-schemas

## Objetivo
Restaurar (a partir do histórico do Git, se presente) ou recriar a infraestrutura de contratos JSON e verificação automatizada ausente na raiz de `segmentation-ensembles/`: `schemas/config.schema.json`, `schemas/instance_prediction.schema.json`, `schemas/ensemble_result.schema.json`, `scripts/check_architecture.py` e `scripts/verify_all.py`.

## Escopo
- **Entra nesta mudança:**
  - Verificação prévia no histórico do Git (`git status` e `git log -n 5 --stat`) para checar se `scripts/` e `schemas/` podem ser restaurados.
  - Criação/restauração dos 3 contratos JSON em `schemas/`:
    - `schemas/config.schema.json`
    - `schemas/instance_prediction.schema.json`
    - `schemas/ensemble_result.schema.json`
  - Criação/restauração de `scripts/check_architecture.py`.
  - Criação/restauração de `scripts/verify_all.py`.
- **Fica explicitamente fora:**
  - Alterações em `src/`, `tests/` ou `config.yaml`.
  - Execução de treinos, inferências ou modificação de resultados experimentais salvos.
  - Remoção ou modificação de pastas ignoradas em `AGENTS.md`.

## Critérios de Aceite
- [ ] **WHEN** o executor inicia a tarefa, **THEN** executa `git status` e `git log -n 5 --stat` antes de recriar qualquer arquivo em `schemas/` ou `scripts/`.
- [ ] **WHEN** `python scripts/check_architecture.py` é executado, **THEN** retorna código `0` confirmando existência dos 3 schemas, ausência de `src/tests/`, `specs/` contendo apenas `capacidades/`, e ausência de imports absolutos ou relativos proibidos entre `semantic`, `instance` e `shared`.
- [ ] **WHEN** `config.yaml` é validado contra `schemas/config.schema.json` via `jsonschema`, **THEN** a validação passa cobrindo o bloco `instance.ensembles` e demais seções de configuração.
- [ ] **WHEN** uma instância serializada compatível com `InstancePrediction` é validada contra `schemas/instance_prediction.schema.json`, **THEN** a validação aceita `image_id`, `model_id`, `boxes`, `labels`, `scores`, `masks` e `metadata`, rejeitando `scores` fora de `[0, 1]`.
- [ ] **WHEN** `python scripts/verify_all.py` é executado, **THEN** roda `check_architecture.py`, valida sintaxe JSON dos 3 schemas, valida `config.yaml` via `jsonschema`, e executa `pytest -q tests/unit`, `tests/integration` e `tests/e2e`, retornando código `0` se tudo passar.
