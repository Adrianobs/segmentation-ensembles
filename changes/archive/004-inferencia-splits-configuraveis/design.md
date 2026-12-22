# Design: 004-inferencia-splits-configuraveis

## Arquivos a Criar / Alterar
- `config.yaml`
- `schemas/config.schema.json`
- `src/config.py`
- `src/semantic/pipeline.py`
- `src/instance/pipeline.py`
- `src/main.py`
- `src/reporting/html_report.py`
- `tests/unit/test_inference_splits.py`
- `specs/capacidades/core_config/SPEC.md`
- `specs/capacidades/semantic_pipeline/SPEC.md`
- `specs/capacidades/instance_pipeline/SPEC.md`
- `specs/capacidades/reporting/SPEC.md`

## Contratos e Schemas
- **`schemas/config.schema.json`:**
  - `inference_splits`: array de strings com `enum: ["train", "val", "test"]`, `minItems: 1`, `uniqueItems: true` (permitido na raiz e em `semantic`, `ensembles`, `instance`, `instance.ensembles` e `panoptic`).
  - `report_split`: string travada em `enum: ["test"]` (default `"test"`).
  - `panoptic`: objeto opcional com `enabled: boolean` e `inference_splits`.
- **Compatibilidade retroativa:**
  - Caso `inference_splits` não esteja definido em um YAML antigo, `PipelineConfig` assume `["val", "test"]` como default seguro (evitando inferência custosa inesperada em `train`).
  - Em `config.yaml` deste repositório, definimos `inference_splits: ["train", "val", "test"]` e `report_split: "test"`.

## Critérios de Aceite (`WHEN/THEN`)
1. **WHEN** `config.yaml` contém `inference_splits` válido (global ou por pipeline) **THEN** o schema valida sem erros e `PipelineConfig.get_inference_splits(scope)` retorna a lista resolvida e sem duplicatas.
2. **WHEN** `report_split` é configurado com valor diferente de `"test"` **THEN** a validação de schema / `load_config` rejeita a configuração.
3. **WHEN** a inferência semântica ou de instâncias roda com `splits=["train", "val", "test"]` **THEN** cada split é salvo em seu próprio subdiretório (`.../<split>/`), em modo `eval()`/`no_grad()` e sem sobrescrita.
4. **WHEN** ensembles de instâncias ou semânticos são executados para múltiplos splits **THEN** as predições são salvas por split e qualquer `fit()` de estratégia é invocado exclusivamente com dados do split `val`.
5. **WHEN** `generate_html_reports` executa em um diretório que contém arquivos de `train`, `val` e `test` **THEN** apenas os dados do split `test` são considerados nos relatórios e testes estatísticos.

## Riscos e Integridade Científica
- **Data leakage:** Garantido que `fit()` de ensembles nunca recebe dados de `train` ou `test`, apenas `val`.
- **Augmentation em inferência:** `infer_semantic_model` e `infer_instance_model` forçam `augment=False`, `model.eval()` e `torch.no_grad()` mesmo quando `split == "train"`.
- **Relatórios:** `report_split` travado em `"test"` e filtragem explícita de CSVs/linhas não-`test` em `src/reporting/html_report.py`.
