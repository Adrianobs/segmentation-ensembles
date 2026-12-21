# Auditoria de Refatoração — `pipelines_segmentacao/`

Este documento registra a auditoria completa dos 14 notebooks em `pipelines_segmentacao/notebooks/` (preservados intactos como referência) e o mapeamento para a arquitetura modular em `pipelines_segmentacao/src/`.

## 1. Notebooks Auditados
1. `pipeline_unificado_segmentacao_ensembles_incerteza.ipynb` e `pipeline_unificado_segmentacao_ensembles_incerteza_refatorado.ipynb` (43 células cada) — Base unificada de treinamento semântico, matriz SMP + Foundation Models, ensembles e incerteza.
2. `Semantic segmentation models with multiple channels.ipynb` (16 células) — Protocolo de 2, 3 e 5 canais, RCAug e métricas de superfície/borda.
3. `segmentation_foundation_models_semantic.ipynb` (33 células) — Foundation Models (`UNI`, `CONCH`, `H0-mini`, `GigaPath`) com adaptadores multiescala.
4. `adaptive_ensemble_multilevel_study.ipynb` (35 células) — Ensembles adaptativos multinível (imagem, região, pixel) e resolução de checkpoints.
5. `pipeline_mask_rcnn_instancias_nucleos.ipynb` (11 células) — Pipeline Mask R-CNN com backbones leves (`MobileNetV3-Large`, `EfficientNet-B0`, `ResNet-18`, `EfficientFormerV2-S0`, `SwiftFormer-XS`, `ResNet-50`) e targets nativos sem COCO.
6. `metricas_contribuicao_ensemble.ipynb` (9 células) — Métricas de contribuição individual de experts em ensembles.
7. `disagreement_ensemble_analysis.ipynb` (9 células) — Análise de discordância em ensembles.
8. `analise_melhoria_ensemble.ipynb` (4 células) — Mapas de erro e melhoria de pixels (`colored_error`).
9. `compare_semantic_masks.ipynb` (4 células) e `semantic_masks_comparison.ipynb` (7 células) — Comparação visual de máscaras semânticas.
10. `create_instance_colored_masks_montages_recursive.ipynb` (3 células) e `create_instance_colored_masks_multi_methods.ipynb` (3 células) — Máscaras coloridas por instância e montagens de overlay de 3 painéis.
11. `criar_splits_e_restaurar_resultados.ipynb` (5 células) — Utilitários de splits e restauração de resultados.

## 2. Duplicações Consolidadas em `src/shared/`
- **`src/shared/io_utils.py`**:
  - Unifica `set_seed`/`seed_everything`, `cleanup_gpu`, `list_images`, `gravar_json`/`ler_json`, escrita atômica de CSVs, `resolve_checkpoint` / `checkpoint_candidates` e leitura segura de `HF_TOKEN` via `os.environ.get("HF_TOKEN")`.
- **`src/shared/datasets.py`**:
  - Unifica `UnifiedSegmentationDataset` / `SegmentationDataset` (suporte a 2, 3 e 5 canais com RCAug) e `NucleiDataset` (leitura de máscaras inteiras crescentes `0 = fundo`, `1..K = núcleos`, geração dinâmica de bounding boxes e máscaras binárias, `collate_detection`).
- **`src/shared/metrics_semantic.py`**:
  - Consolida cálculo de matriz de confusão (`TP, FP, FN, TN`), métricas por imagem e agregadas (39 métricas semânticas incluindo Dice/F1, IoU/Jaccard, Precision, Recall, Specificity, Accuracy, Balanced Accuracy, MCC, Cohen's Kappa, Volumetric Similarity, HD, HD95, ASD, ASSD, Boundary F1, etc.).
- **`src/shared/metrics_instance.py`**:
  - Consolida métricas de segmentação por instâncias (`PQ`, `DQ`, `SQ`, `AJI`, `AJI+`, `AP50`, `AP75`, `mAP`) além das métricas semânticas da máscara binarizada.
- **`src/shared/visualization.py`**:
  - Consolida geração de montagens comparativas, `create_colored_mask`, `make_overlay` (3 painéis na resolução original) e mapas de erro/melhoria (`colored_improvement`) usando exclusivamente `matplotlib` com backend `Agg`.
- **`src/shared/evaluator.py`**:
  - Consolida a avaliação persistente em disco (`metrics_models_test.csv`, `metrics_models_test_per_image.csv`, `metrics_ensembles_test.csv`, `metrics_ensembles_test_per_image.csv`, `resumo_melhoria_pixels.csv`, `metrics_instances_test.csv`, `metrics_instances_test_per_image.csv`), separada da geração de relatórios HTML.

## 3. Código Morto e Lixo Técnico Removido
- **Google Drive / Colab**: Removidas todas as referências a `google.colab` e `/content/drive` (ex.: `analise_melhoria_ensemble.ipynb`).
- **Instalações em Runtime**: Removidos todos os comandos `!pip install` / `%pip install` (ex.: `create_instance_colored_masks_*.ipynb`, `pipeline_mask_rcnn_instancias_nucleos.ipynb`, `segmentation_foundation_models_semantic.ipynb`).
- **Widgets Jupyter**: Removidos `ipywidgets`, `IPython.display.display()` e barras interativas exclusivas de notebook.
- **Busca Exaustiva de Threshold**: Removidas rotinas antigas de grid-search de limiar em `test`; substituídas exclusivamente por limiar fixo ou `otsu` definido na configuração.
- **Células Comentadas e Duplicatas**: Eliminadas células obsoletas e implementações redundantes de `ConvBlock`/`UpBlock` e `read_mask` espalhadas pelos 14 notebooks.

## 4. Compatibilidade Legada Preservada
Todos os caminhos de leitura e escrita existentes foram mantidos 100% compatíveis:
- `datasets/<DATASET_NAME>/<RESOLUCAO>/{train,val,test}/{images,masks}`
- `pesos_salvos/`
- `semantic_outputs/`
- `ensembles/`
- `analises_resultados/<dataset>/<resolucao>/`
