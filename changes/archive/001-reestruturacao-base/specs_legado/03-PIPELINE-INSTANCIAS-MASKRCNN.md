# 03 — Pipeline de Segmentação por Instâncias (Mask R-CNN)

## Requisitos Funcionais
1. **Backbones Leves:** Suportar treinamento sequencial e retomada de checkpoints para `MobileNetV3-Large`, `EfficientNet-B0`, `ResNet-18`, `EfficientFormerV2-S0`, `SwiftFormer-XS` e `ResNet-50` acoplados à `MaskRCNN` (Torchvision + `timm`) com FPN e heads leves otimizados para histopatologia[cite: 14].
2. **Targets Nativos sem COCO:** Ler diretamente as máscaras padrão-ouro onde `0 = fundo` e inteiros crescentes `1..K` identificam cada núcleo, gerando bounding boxes e máscaras binárias dinamicamente no `Dataset`[cite: 14].
3. **Saídas Padronizadas:**
   - Máscaras de instâncias com IDs inteiros crescentes (`.png` / `.npy`);
   - Máscaras binárias (para comparação direta com os modelos semânticos e composição de futuros ensembles híbridos);
   - Máscaras coloridas por instância e montagens de overlay de 3 painéis na resolução original[cite: 14].