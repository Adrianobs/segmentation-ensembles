# Proposal: 004-integracao-pipeline-instancias

## Objetivo
Integrar as estratégias plugáveis de `src/instance/ensembles/` em `src/instance/pipeline.py` e `src/main.py`, alinhando o pipeline de instâncias às operações do pipeline semântico (`train`, `continue_training`, `inference`, `ensembles`, `evaluate_models`, `evaluate_ensembles`, `contribution`, `uncertainty`) controladas por `config.yaml`.

## Escopo
- **Entra:**
  - `run_instance_ensembles(cfg, run_names)`: executa métodos habilitados em `cfg.instance["ensembles"]["methods"]` via `build_instance_ensemble`, salvando máscaras de instância em `instance_outputs/<dataset>/<resolution>/ensembles/<method>/instance_masks/`.
  - `run_instance_contribution(cfg, run_names)`: calcula contribuição relativa/leave-one-out simplificada por modelo e salva CSV em `analysis_dir`.
  - `run_instance_uncertainty(cfg, run_names)`: estima incerteza/variância média entre modelos (divergência de presença de instâncias) e salva mapas/resumo em `analysis_dir`.
  - Integração em `src/main.py` das operações `train`, `continue_train`/`continue_training`, `inference`, `ensembles`, `evaluate`/`evaluate_models`, `evaluate_ensembles`, `contribution` e `uncertainty` para `task in ("instance", "both")`.
  - Suporte aos aliases `continue_training -> continue_train` na CLI.
  - Testes unitários/integração em `tests/unit/test_instance_pipeline_integration.py`.
- **Fica explicitamente fora:**
  - Alterar a lógica interna das estratégias já existentes em `src/instance/ensembles/`.
  - Importar qualquer módulo de `src/semantic/` dentro de `src/instance/`.
  - Alterar resultados experimentais salvos ou `notebooks/`.

## Critérios de Aceite
- **WHEN** `run_instance_ensembles` é chamado com ≥ 2 modelos e métodos habilitados em `config.yaml` **THEN** carrega as predições de instância, executa cada estratégia registrada em `src/instance/ensembles/registry.py` e grava `.npy` + `.png` em `instance_masks/`.
- **WHEN** `run_instance_contribution` é chamado com ≥ 2 modelos **THEN** grava `instance_contribution.csv` em `analysis_dir` com colunas `model`, `mean_instances`, `agreement_with_union`.
- **WHEN** `run_instance_uncertainty` é chamado com ≥ 2 modelos **THEN** grava `instance_uncertainty.csv` em `analysis_dir` com colunas `image`, `mean_iou_disagreement`, `instance_count_std`.
- **WHEN** `src/main.py` recebe `--task instance --ops ensembles,evaluate_models,evaluate_ensembles,contribution,uncertainty` (ou `continue_training`) **THEN** despacha todas as operações correspondentes sem erro.
- **WHEN** `python scripts/verify_all.py` é executado **THEN** todas as verificações passam (status verde).
