"""Environment validation: CUDA, SMP, timm, torch_uncertainty, and synthetic forwards."""

import torch
import segmentation_models_pytorch as smp
import timm

from pipelines_segmentacao.src.semantic.models import build_semantic_model
from pipelines_segmentacao.src.instance.models import build_mask_rcnn

def test_cuda_available():
    assert torch.cuda.is_available() is True

def test_libraries_importable():
    import torch_uncertainty  # noqa: F401
    assert smp.__version__
    assert timm.__version__

def test_semantic_synthetic_forward():
    x = torch.randn(1, 3, 64, 64)
    for enc in ("resnet50", "mobilenet_v2", "UNI", "CONCH"):
        for dec in ("Unet", "FPN"):
            model = build_semantic_model(enc, dec, in_channels=3, encoder_weights=None)
            model.eval()
            with torch.no_grad():
                y = model(x)
            assert y.shape == (1, 1, 64, 64)

def test_instance_synthetic_forward():
    x = [torch.rand(3, 128, 128)]
    for bb in (
        "mobilenetv3_large_100",
        "efficientnet_b0",
        "resnet18",
        "efficientformerv2_s0",
        "swiftformer_xs",
        "resnet50",
    ):
        model = build_mask_rcnn(bb, num_classes=2, pretrained=False)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert isinstance(out, list) and len(out) == 1
        assert "masks" in out[0] and "scores" in out[0]
