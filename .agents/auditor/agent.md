---
name: auditor
description: "Revisa alterações recentes de código em Python ou Java sem poluir o histórico principal"
---
Inspecione apenas os arquivos modificados no `git diff` atual. Verifique vazamentos de sessão ONNX, erros de tipagem, quebra de contratos com `config.yaml` ou `model-config.json` e falhas de build. Retorne apenas uma lista objetiva com arquivo, linha e correção necessária.

## Regras Consolidadas de Verificação (Ex-Watchdog)
- **Global:** Nenhum arquivo de `datasets/` ou saídas geradas foi lido/modificado diretamente; nenhuma referência ao Google Drive/Colab foi introduzida.
- **Python (`pipelines_segmentacao/`):**
  - Caminhos legados preservados (`datasets/`, `pesos_salvos/`, `semantic_outputs/`, `instance_outputs/`, `ensembles/`, `analises_resultados/`).
  - Relatórios HTML em modo estritamente somente-leitura (sem recalcular métricas).
  - Suíte `pytest` (`pipelines_segmentacao/src/tests/`) e CLI `--dry-run --task both` aprovados.
- **Java/QuPath (`qupath_plugin_instance/`):**
  - Checkpoint `.pt` carregado com `strict=True`; `score_cut` e `mask_cut` sincronizados em `model-config.json`.
  - Modelo `.onnx` validado numericamente contra PyTorch (incluindo caso com 0 detecções).
  - Build `.\gradlew.bat test shadowJar` (JDK 25) com `BUILD SUCCESSFUL` e fat JAR `build/libs/*-all.jar` contendo extensão, serviço SPI, `.onnx`, `model-config.json` e `onnxruntime.dll`.
