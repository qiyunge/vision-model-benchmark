import pytest
import torch

from vision_model_benchmark.models import (
    ModelName,
    ModelSpec,
    TrainingMode,
    build_model,
)


@pytest.mark.parametrize("name", list(ModelName))
def test_build_model(name: ModelName):
    spec = ModelSpec(
        name=name,
        training_mode=TrainingMode.FROM_SCRATCH,
        num_classes=10,
    )
    model = build_model(spec)

    assert isinstance(model, torch.nn.Module)
    assert all(p.requires_grad for p in model.parameters())

    model.eval()

    images = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        logits = model(images)

    assert logits.shape == (2, spec.num_classes)
    assert torch.isfinite(logits).all()
