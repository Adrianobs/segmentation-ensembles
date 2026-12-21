# 04 — Avaliação Persistente e Relatórios HTML Compactos

## Separação Estrita de Responsabilidades
1. **Etapa de Avaliação (`src/shared/evaluator.py`):**
   - Lê predições salvas em disco e persiste em `analises_resultados/<dataset>/<resolucao>/`:
     - Semântica: `metrics_models_test.csv`, `metrics_models_test_per_image.csv`, `metrics_ensembles_test.csv`, `metrics_ensembles_test_per_image.csv`, `resumo_melhoria_pixels.csv`[cite: 11].
     - Instâncias: `metrics_instances_test.csv`, `metrics_instances_test_per_image.csv` (contendo tanto métricas semânticas da máscara binarizada quanto `PQ`, `DQ`, `SQ`, `AJI`, `AJI+`, `AP50`, `AP75`, `mAP`)[cite: 14].
2. **Etapa de Relatório (`src/reporting/html_report.py`):**
   - **Modo Somente-Leitura:** Nunca recalcula métricas nem gera novos CSVs[cite: 11]. Lê apenas as tabelas já persistidas e `history@*.csv` (com fallback para o histórico dentro do `.pth`)[cite: 11].
   - Gera relatórios HTML compactos separados ou unificados para **Semântica**, **Ensembles/Contribuição** e **Instâncias**, incluindo testes estatísticos pareados (Wilcoxon / Friedman + Holm / Bootstrap IC 95%) e painéis visuais[cite: 11].