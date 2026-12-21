# 00 — Auditoria de Notebooks, Deduplicação e Limpeza

## Objetivo
Analisar todos os notebooks em `notebooks/` antes de gerar código em `src/` para eliminar duplicação, remover lixo técnico e consolidar módulos compartilhados.

## Tarefas Obrigatórias
1. **Mapeamento de Duplicações:** Identificar funções repetidas entre os notebooks de semântica, foundation models, ensembles, instâncias (`Mask R-CNN`), métricas de contribuição e geração de montagens/overlays (ex.: carregamento de pares imagem-máscara, cálculo de Dice/IoU/HD95, salvamento de CSVs, plots de histórico `history@*.csv` e fallback via checkpoint `.pth`)[cite: 11, 12, 14].
2. **Consolidação em `src/shared/`:**
   - `shared/io_utils.py`: Resolução de caminhos, leitura/escrita atômica de CSVs/JSONs e carregamento seguro de checkpoints.
   - `shared/datasets.py`: Carregamento de splits (`train`, `val`, `test`) para 2, 3 e 5 canais (semântica) e máscaras inteiras crescentes (instâncias)[cite: 11, 14].
   - `shared/metrics_semantic.py`: Todas as 39 métricas semânticas por imagem e agregadas[cite: 11].
   - `shared/metrics_instance.py`: Métricas de instância (`PQ`, `DQ`, `SQ`, `AJI`, `AJI+`, `AP50`, `AP75`, `mAP`)[cite: 14].
   - `shared/visualization.py`: Montagens comparativas, overlays de instâncias (`create_instance_colored_masks_montages`) e mapas de erro (`colored_improvement`) com backend `Agg`[cite: 11, 14].
3. **Remoção de Lixo:**
   - Eliminar código morto, células comentadas, widgets Jupyter (`ipywidgets`, `display()`), `!pip install`, referências ao Google Drive e rotinas antigas de grid-search de limiar[cite: 11, 13].
   - Garantir que tokens (ex.: `HF_TOKEN`) sejam lidos exclusivamente de variáveis de ambiente (`os.environ.get("HF_TOKEN")`)[cite: 11].
4. **Entregável da Auditoria:** Gerar `pipelines_segmentacao/AUDIT_REFATORACAO.md` documentando o que foi unificado e o que foi descartado.