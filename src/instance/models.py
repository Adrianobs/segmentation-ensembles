"""Mask R-CNN models with lightweight timm/torchvision backbones."""

from __future__ import annotations

from collections import OrderedDict

import timm
import torch
from torch import nn
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.ops import FeaturePyramidNetwork

OUT_INDICES_MAP: dict[str, tuple[int, ...]] = {
    "efficientformerv2_s0": (0, 1, 2, 3),
    "swiftformer_xs": (0, 1, 2, 3),
}

class TimmFPNBackbone(nn.Module):
    """Wrap any timm feature_extractor with a FeaturePyramidNetwork for Mask R-CNN."""

    def __init__(self, model_name: str, pretrained: bool = True, out_channels: int = 256) -> None:
        super().__init__()
        out_indices = OUT_INDICES_MAP.get(model_name, (1, 2, 3, 4))
        try:
            self.body = timm.create_model(
                model_name,
                pretrained=pretrained,
                features_only=True,
                out_indices=out_indices,
            )
        except IndexError:
            self.body = timm.create_model(
                model_name,
                pretrained=pretrained,
                features_only=True,
                out_indices=(0, 1, 2, 3),
            )
        in_channels_list = self.body.feature_info.channels()
        self.fpn = FeaturePyramidNetwork(in_channels_list=in_channels_list, out_channels=out_channels)
        self.out_channels = out_channels
        self.num_feature_maps = len(in_channels_list)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.body(x)
        feat_dict = OrderedDict((str(i), f) for i, f in enumerate(feats))
        return self.fpn(feat_dict)

def build_mask_rcnn(
    backbone_name: str = "resnet18",
    num_classes: int = 2,
    pretrained: bool = True,
) -> MaskRCNN:
    """Build MaskRCNN with FPN for lightweight histopathology backbones."""
    if backbone_name == "resnet50":
        backbone = resnet_fpn_backbone(backbone_name="resnet50", weights="DEFAULT" if pretrained else None)
        n_maps = 5
        sizes = ((16,), (32,), (64,), (128,), (256,))
    else:
        backbone = TimmFPNBackbone(backbone_name, pretrained=pretrained, out_channels=256)
        n_maps = backbone.num_feature_maps
        base_sizes = (16, 32, 64, 128, 256)
        sizes = tuple((base_sizes[i],) for i in range(n_maps))

    anchor_generator = AnchorGenerator(
        sizes=sizes,
        aspect_ratios=((0.5, 1.0, 2.0),) * n_maps,
    )
    model = MaskRCNN(
        backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
    )
    if backbone_name == "efficientformerv2_s0":
        # EfficientFormerV2-S0 attention requires 7x7 tokens at stride 32 -> fixed 224x224 input
        model.transform.min_size = (224,)
        model.transform.max_size = 224
        model.transform.fixed_size = (224, 224)
    return model
