# Proposal: 004-inferencia-splits-configuraveis

## Objetivo
Permitir configurar quais subsets (`train`, `val`, `test`) serão submetidos à inferência de modelos individuais e de ensembles na segmentação semântica e de instâncias (com contrato preparado para futura segmentação panóptica), garantindo que todas as análises, métricas finais, testes estatísticos e relatórios continuem sendo calculados exclusivamente sobre o split `test`.

## Escopo
- **Inclui:**
  - Nova chave `inference_splits` e `report_split: "test"` em `config.yaml`, validadas em `schemas/config.schema.json` e carregadas em `src/config.py` (com suporte a override por pipeline: `semantic`, `ensembles`, `instance`, `instance.ensembles` e placeholder `panoptic`).
  - Inferência de modelos semânticos (`src/semantic/pipeline.py`) e de instâncias (`src/instance/pipeline.py`) iterando sobre os splits configurados, salvando saídas isoladas por split (`.../<split>/`).
  - Ensembles semânticos e de instâncias gerando predições por split, garantindo que qualquer `fit()` de estratégia ocorra exclusivamente no split `val`.
  - Avaliação (`src/main.py`) e relatórios HTML (`src/reporting/html_report.py`) consumindo exclusivamente o split `test`.
  - Testes unitários e de integração cobrindo todos os cenários `WHEN/THEN`.
- **Exclui:**
  - Implementação de modelos panópticos reais (apenas contrato/configuração futura).
  - Re-treinamento de modelos reais ou modificação de resultados experimentais salvos.

## Critérios de Aceite
- [ ] `config.yaml` e `schemas/config.schema.json` validam `inference_splits` (global e por pipeline) e travam `report_split` em `"test"`.
- [ ] Inferência semântica e de instâncias geram saídas em diretórios isolados por split (`.../train/`, `.../val/`, `.../test/`) com `model.eval()` e `torch.no_grad()`.
- [ ] Ensembles rodam `predict()` nos splits configurados e `fit()` (quando aplicável) exclusivamente no split `val`.
- [ ] `src/reporting/html_report.py` e avaliações em `src/main.py` ignoram saídas/CSVs de `train` e `val`, reportando apenas `test`.
- [ ] `python scripts/verify_all.py` passa integralmente (`PASS`).
