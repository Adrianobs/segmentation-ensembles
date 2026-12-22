# Design: 002-ensembles-instancias-bagging-boosting

## Arquitetura Modular (`src/instance/ensembles/`)

A estrutura separa contratos, infraestrutura compartilhada e plugins de estratégia (1 método = 1 arquivo):

```text
src/instance/ensembles/
├── __init__.py
├── base.py                         # Contrato abstrato InstanceEnsembleStrategy
├── registry.py                     # Decorator @register_instance_ensemble + factory
├── matching.py                     # IoU de box/máscara + matching guloso ou Húngaro
├── features.py                     # Extrator tabular de features por cluster/instância
├── bagging/
│   ├── __init__.py
│   ├── baseline_mean.py            # instance_baseline_mean
│   ├── softmax_gate.py             # instance_softmax_gate
│   └── boundary_aware.py           # instance_boundary_aware_fusion
└── boosting/
    ├── __init__.py
    ├── meta_boosting_scorer.py     # instance_meta_boosting_scorer
    └── hard_example_reweight.py    # instance_hard_example_reweight
```

### Contratos dos Módulos Compartilhados
- **`base.py`**: define a classe abstrata `InstanceEnsembleStrategy` com:
  - `fit(val_preds, val_gts) -> self`: opcional/no-op por padrão para estratégias sem ajuste.
  - `predict(model_preds) -> dict`: retorna estrutura compatível com `schemas/ensemble_result.schema.json`.
- **`registry.py`**: mantém registro leve de estratégias via `@register_instance_ensemble("nome")`, helpers de listagem/desregistro (útil em testes e remoção segura) e factory `build_instance_ensemble(name, **params)` orientada pelo `config.yaml`.
- **`matching.py`**: concentra cálculo de IoU de box e de máscara, além de agrupamento **guloso** ou **algoritmo Húngaro** (`scipy.optimize.linear_sum_assignment` ou fallback guloso) para que nenhum plugin reimplemente matching.
- **`features.py`**: extrai features padronizadas por cluster/instância candidata:
  - scores por expert;
  - concordância / `n_votos` e fração de experts concordantes;
  - IoU médio intra-cluster;
  - área e razão de aspecto;
  - entropia média da *soft mask*;
  - confiança média na região de borda.

### As 5 Estratégias Iniciais
1. **`bagging/baseline_mean.py` (`instance_baseline_mean`)**:
   - `fit`: no-op.
   - `predict`: média simples das *soft masks* e das bounding boxes de cada cluster válido (`n_votos >= min_votes`); score final ponderado pela fração de experts concordantes.
2. **`bagging/softmax_gate.py` (`instance_softmax_gate`)**:
   - `fit`: ajusta os pesos de um gate *softmax* exclusivamente em `val_preds`/`val_gts` usando as features de probabilidade e incerteza de `features.py`.
   - `predict`: aplica o gate para ponderar a fusão das *soft masks* e boxes de cada cluster.
3. **`bagging/boundary_aware.py` (`instance_boundary_aware_fusion`)**:
   - `fit`: estima desempenho de borda dos experts na validação (ou opera com confiança local se não ajustado).
   - `predict`: separa miolo e borda por erosão/dilatação morfológica da máscara de consenso (largura controlada por `boundary_width`) e pondera a borda com base na confiança local/desempenho de borda dos experts.
4. **`boosting/meta_boosting_scorer.py` (`instance_meta_boosting_scorer`)**:
   - `fit`: extrai features tabulares (`features.py`) por instância candidata em `val` e treina um `HistGradientBoostingClassifier` (`scikit-learn`, CPU, sem dependências pesadas) para classificar TP vs. FP.
   - `predict`: recalibra o score final das instâncias candidatas e filtra falsos positivos conforme limiar configurado.
5. **`boosting/hard_example_reweight.py` (`instance_hard_example_reweight`)**:
   - Componente modular para **boosting sequencial no treinamento**.
   - Recebe predições do estágio anterior e ground truth (`val`/treino interno) e gera *sample weights* por imagem/instância focados em falsos negativos (FN), falsos positivos (FP) e bordas de baixo IoU (parâmetro `reweight_alpha`), prontos para alimentar a próxima rodada do detector sem acoplar nem alterar a arquitetura base do Mask R-CNN.

## Como Adicionar ou Remover um Método Futuro (3 Passos)
1. **Criar (ou apagar) o arquivo** em `src/instance/ensembles/bagging/` ou `src/instance/ensembles/boosting/` herdando de `InstanceEnsembleStrategy` (ex.: `wbf.py`, `soft_nms.py`, `mask_nms.py`, `voting.py`).
2. **Registrar (ou remover) o decorator** `@register_instance_ensemble("nome_do_metodo")` e sua importação no `__init__.py` do subpacote.
3. **Ligar/desligar a flag** correspondente no bloco `instance.ensembles.methods` em `config.yaml` (sem tocar no código dos demais métodos).

## Arquivos a Criar / Alterar
- **Criar em `src/instance/ensembles/`:**
  - `src/instance/ensembles/base.py`
  - `src/instance/ensembles/registry.py`
  - `src/instance/ensembles/matching.py`
  - `src/instance/ensembles/features.py`
  - `src/instance/ensembles/bagging/__init__.py`
  - `src/instance/ensembles/bagging/baseline_mean.py`
  - `src/instance/ensembles/bagging/softmax_gate.py`
  - `src/instance/ensembles/bagging/boundary_aware.py`
  - `src/instance/ensembles/boosting/__init__.py`
  - `src/instance/ensembles/boosting/meta_boosting_scorer.py`
  - `src/instance/ensembles/boosting/hard_example_reweight.py`
- **Alterar (quando implementar):**
  - `src/instance/ensembles/__init__.py`
  - `config.yaml` (adicionar bloco `instance.ensembles`)
  - `schemas/config.schema.json` (validar novo bloco `instance.ensembles`, se aplicável)
- **Criar em `tests/unit/`:**
  - `tests/unit/test_instance_ensemble_registry.py`
  - `tests/unit/test_instance_matching.py`
  - `tests/unit/test_instance_features.py`
  - `tests/unit/test_instance_bagging.py`
  - `tests/unit/test_instance_boosting.py`

## Contratos e Schemas
- **Entrada:** predições por expert compatíveis com `schemas/instance_prediction.schema.json`.
- **Saída:** resultado do ensemble compatível com `schemas/ensemble_result.schema.json`.
- **Configuração proposta em `config.yaml`:**
```yaml
instance:
  ensembles:
    iou_threshold: 0.5
    matching_algorithm: "hungarian" # "greedy" ou "hungarian"
    min_votes: 1
    boundary_width: 3
    reweight_alpha: 2.0
    score_threshold: 0.5
    methods:
      instance_baseline_mean:
        enabled: true
      instance_softmax_gate:
        enabled: true
      instance_boundary_aware_fusion:
        enabled: true
        boundary_width: 3
      instance_meta_boosting_scorer:
        enabled: true
        score_threshold: 0.5
      instance_hard_example_reweight:
        enabled: false
        reweight_alpha: 2.0
```

## Riscos e Integridade Científica
- **Zero data leakage:** todo `fit(val_preds, val_gts)` (`softmax_gate`, `boundary_aware` e `meta_boosting_scorer`) ocorre **exclusivamente** no split de validação (`val`), nunca em `test`.
- **Splits por paciente:** `hard_example_reweight` deve operar apenas sobre IDs pertencentes ao split interno permitido, preservando o agrupamento por paciente definido pelo pipeline.
- **Integridade numérica e shapes:** validar shapes compatíveis de *soft masks* e boxes, `dtype` float para probabilidades e faixa `[0, 1]` na saída dos scores e máscaras fundidas.
- **Compatibilidade retroativa:** nenhum arquivo fora de `src/instance/ensembles/` precisa alterar sua arquitetura base; métodos desligados em `config.yaml` não impactam o pipeline atual.
