# Arquitetura — `segmentation-ensembles`

## Árvore de Pastas
```text
config.yaml                  # Configuração central e feature flags
AGENTS.md                    # Regras persistentes e leitura econômica
agents/{planejador,implementador,auditor}.yaml
schemas/                     # Contratos JSON (config, instance_prediction, ensemble_result)
specs/capacidades/           # Specs vivas por domínio (core_config, shared_data_metrics, semantic_pipeline, instance_pipeline, reporting)
changes/{_template,archive}/ # Propostas versionadas e histórico
src/
  config.py, main.py         # Config e CLI unificada
  shared/                    # Datasets, splits, I/O, métricas e avaliação
  semantic/
    models.py, pipeline.py
    ensembles/{registry,core}.py
  instance/
    models.py, pipeline.py
    ensembles/{base,registry,noop}.py
  reporting/html_report.py
tests/{unit,integration,e2e}/
scripts/{check_architecture,verify_all}.py
```

## Fluxo de Dados
- **Semântico:** `datasets -> shared/datasets -> semantic/models -> probs (E,H,W) -> semantic/ensembles -> shared/metrics_semantic -> reporting`.
- **Instâncias:** `datasets -> shared/datasets -> instance/models -> InstancePrediction (schema) -> instance/ensembles -> shared/metrics_instance -> reporting`.

## Como Adicionar ou Remover uma Feature em 3 Passos
1. **Planejar:** copiar `changes/_template/` para `changes/NNN-feature/` e preencher `proposal.md`, `design.md`, `tasks.md`.
2. **Implementar:** criar **um único arquivo** (ex.: `src/instance/ensembles/wbf.py`) decorado com `@register_instance_ensemble("wbf")` e importar no `__init__.py` do pacote; para remover, basta remover o arquivo/import ou desabilitar no `config.yaml`.
3. **Validar:** rodar `python scripts/verify_all.py` e mover a pasta para `changes/archive/`.

## Leitura Recomendada por Tarefa
- **Planejar feature:** `ARCHITECTURE.md` + `specs/capacidades/<dominio>/SPEC.md` + `schemas/`.
- **Implementar ensemble semântico:** `src/semantic/ensembles/registry.py` + `core.py`.
- **Implementar ensemble de instância:** `src/instance/ensembles/base.py` + `registry.py` + `noop.py`.
- **Auditar mudança:** `changes/NNN-.../` + `schemas/` + saída de `python scripts/verify_all.py`.
