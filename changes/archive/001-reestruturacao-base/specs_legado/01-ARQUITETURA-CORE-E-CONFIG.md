# 01 — Arquitetura Core, Configuração Central e Orquestrador Mestre

## Ponto de Entrada Único (`src/main.py`)
Deve permitir rodar qualquer combinação de paradigma e operação via CLI ou arquivo de configuração:
- `--task`: `semantic` | `instance` | `both`
- `--ops`: lista separada por vírgula entre `train`, `continue_train`, `inference`, `ensembles`, `evaluate`, `contribution`, `report`[cite: 11]
- `--dataset`: nome do dataset em `datasets/<DATASET_NAME>`[cite: 11]
- `--models`: filtro opcional de modelos/backbones específicos
- `--dry-run`: executa validação rápida com subconjunto mínimo / dados sintéticos para teste no Docker

## Configuração Central (`src/config.py` + `configs/default.yaml`)
- Concentra hiperparâmetros globais (seed, batch size, épocas, LR, early stopping, AMP, canais `2/3/5`, threshold fixo ou `otsu`)[cite: 11, 14].
- Define listas independentes de modelos para `semantic` (encoders SMP + Foundation Models) e `instance` (backbones leves da Mask R-CNN)[cite: 11, 14].
- Define os quartetos/grupos de ensembles e métodos de fusão[cite: 11].