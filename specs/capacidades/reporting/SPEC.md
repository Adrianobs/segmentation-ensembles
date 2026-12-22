# Capacidade: `reporting`

## Escopo
- `src/reporting/html_report.py`: geração de relatórios HTML compactos com métricas e visualizações.

## Regras
- Relatórios consomem saídas padronizadas (CSVs/JSONs) e não executam treino nem inferência.
- Saídas geradas permanecem em diretórios ignorados pelo controle de contexto.

## Cenários
- **WHEN** `html_report.py` recebe métricas padronizadas (CSVs/JSONs) **THEN** gera um arquivo HTML compacto sem disparar treino ou inferência.
- **WHEN** relatórios são gravados em diretórios de saída **THEN** permanecem ignorados por `AGENTS.md`, `.aiignore` e `.geminiignore`.
- **WHEN** `analysis_dir` contém CSVs de `train`, `val` e `test` (ou coluna `split` mista) **THEN** `generate_html_reports` ignora explicitamente qualquer split diferente de `"test"`.
