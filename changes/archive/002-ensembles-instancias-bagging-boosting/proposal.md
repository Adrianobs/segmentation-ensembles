# Proposal: 002-ensembles-instancias-bagging-boosting

## Objetivo
Planejar uma arquitetura modular e extensível para **ensembles de instâncias** em `src/instance/ensembles/`, permitindo plugar e remover métodos de forma isolada (1 método = 1 arquivo + registro no `registry` + flag no `config.yaml`).

Esta proposta define a infraestrutura compartilhada (`base.py`, `registry.py`, `matching.py`, `features.py`) e **5 estratégias iniciais** — 3 de *bagging* e 2 de *boosting* — respeitando `schemas/instance_prediction.schema.json` e `schemas/ensemble_result.schema.json`.

## Escopo
- **Entra nesta mudança:**
  - Contratos e utilitários compartilhados em `src/instance/ensembles/`: `base.py`, `registry.py`, `matching.py`, `features.py`.
  - 3 estratégias de *bagging* em `src/instance/ensembles/bagging/`:
    1. `baseline_mean.py` (`instance_baseline_mean`)
    2. `softmax_gate.py` (`instance_softmax_gate`)
    3. `boundary_aware.py` (`instance_boundary_aware_fusion`)
  - 2 estratégias de *boosting* em `src/instance/ensembles/boosting/`:
    4. `meta_boosting_scorer.py` (`instance_meta_boosting_scorer`)
    5. `hard_example_reweight.py` (`instance_hard_example_reweight`)
  - Bloco de feature flags e hiperparâmetros em `config.yaml` (e ajuste em `schemas/config.schema.json`, se aplicável).
  - Testes unitários em CPU com predições sintéticas (sem GPU nem datasets reais).
- **Fica explicitamente fora:**
  - Alteração da arquitetura base do Mask R-CNN ou dos loops principais de treino/inferência em `src/instance/`.
  - Execução de treinos completos ou modificação de resultados experimentais salvos.
  - Novos métodos futuros além dos 5 iniciais (ex.: WBF, Soft-NMS, Mask-NMS, voting), apenas documentados como exemplos de extensão.

## Critérios de Aceite
- [ ] **WHEN** um novo método é decorado com `@register_instance_ensemble("nome")` **THEN** ele pode ser instanciado via factory do `registry.py` a partir do `config.yaml` e removido sem alterar outros plugins.
- [ ] **WHEN** predições sintéticas de múltiplos experts são passadas ao `matching.py` **THEN** o alinhamento via IoU de box/máscara (guloso ou Húngaro) agrupa instâncias correspondentes de forma determinística e respeitando `iou_threshold`.
- [ ] **WHEN** `instance_baseline_mean` recebe um cluster válido **THEN** retorna a média simples das *soft masks* e boxes no cluster, com score ponderado pela fração de experts concordantes e saída compatível com `schemas/ensemble_result.schema.json`.
- [ ] **WHEN** `instance_softmax_gate` executa `fit(val_preds, val_gts)` apenas em validação e depois `predict(model_preds)` **THEN** pondera *soft masks* e boxes usando features de incerteza/probabilidade (`features.py`), mantendo valores em `[0, 1]`.
- [ ] **WHEN** `instance_boundary_aware_fusion` funde um cluster **THEN** separa miolo e borda por erosão/dilatação morfológica (parâmetro `boundary_width`) e pondera a borda pela confiança local ou desempenho de borda dos experts na validação.
- [ ] **WHEN** `instance_meta_boosting_scorer` executa `fit(val_preds, val_gts)` **THEN** treina um `HistGradientBoostingClassifier` (scikit-learn, CPU) sobre features tabulares de `features.py` e recalibra o score final (TP vs. FP) em `[0, 1]`, filtrando falsos positivos.
- [ ] **WHEN** `instance_hard_example_reweight` recebe predições do estágio anterior e ground truth (`val`/treino interno) **THEN** gera *sample weights* finitos e positivos focados em falsos negativos, falsos positivos e bordas de baixo IoU, sem alterar o Mask R-CNN.
- [ ] **WHEN** todos os testes unitários são executados em CPU com dados sintéticos **THEN** passam 100%, sem depender de GPU, datasets reais ou novas dependências pesadas.
