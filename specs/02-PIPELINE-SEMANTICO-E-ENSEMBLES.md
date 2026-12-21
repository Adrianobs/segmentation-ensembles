# 02 — Pipeline Semântico, Foundation Models, Ensembles e Incerteza

## Requisitos Funcionais
1. **Protocolo de Treinamento:** Preservar integralmente o protocolo de 2, 3 e 5 canais e o pipeline de data augmentation **RCAug** do notebook base[cite: 11].
2. **Backbones Padronizados:** Suportar encoders SMP tradicionais (`resnet50`, `resnest50d`, `mobilenet_v2`, etc.) e Foundation Models (`UNI`, `CONCH`, `H0-mini`, `GigaPath`) via adaptador multiescala acoplado aos decoders SMP (`Unet`, `FPN`, `DeepLabV3Plus`, etc.)[cite: 11].
3. **Thresholding:** Usar exclusivamente limiar fixo ou `otsu` definido na configuração (sem busca de limiar)[cite: 11].
4. **Ensembles e Incerteza (`TorchUncertainty`):**
   - Implementar fusão uniforme (baseline) e regras adaptativas guiadas por discordância em nível de imagem, região e pixel[cite: 10, 11].
   - Calcular métricas de incerteza (`predictive_entropy`, `expected_entropy`, `mutual_information`, `variance`, `disagreement`, `variation_ratio`) e contribuição individual de cada expert (`contribution@<metodo>.csv`)[cite: 11].