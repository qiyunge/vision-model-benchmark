import pytest
import torch

from vision_model_benchmark.models import (
    ModelName,
    ModelSpec,
    TrainingMode,
    build_model,
)


@pytest.mark.parametrize("name", list(ModelName))
@pytest.mark.parametrize("num_classes", [2])
def test_build_model(name: ModelName, num_classes: int):
    spec = ModelSpec(
        name=name,
        training_mode=TrainingMode.FROM_SCRATCH,
    )
    model = build_model(spec, num_classes=num_classes)

    assert isinstance(model, torch.nn.Module)
    assert all(p.requires_grad for p in model.parameters())

    model.eval()

    images = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        logits = model(images)

    assert logits.shape == (2, num_classes)
    assert torch.isfinite(logits).all()
