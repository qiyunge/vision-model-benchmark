import pytest
import torch
from PIL import Image

from vision_model_benchmark.data.contracts import TransformSpec
from vision_model_benchmark.data.transforms import create_transform


def test_invalid_transform_spec():

    with pytest.raises(ValueError):
        TransformSpec(resize_size=224, crop_size=256)


def test_transform_output():
    spec = TransformSpec(resize_size=256, crop_size=224)
    transform = create_transform(spec, augment=True)
    image = Image.new("RGB", (300, 300), color=(128, 64, 32))
    output = transform(image)

    assert isinstance(output, torch.Tensor)
    assert output.shape == (3, 224, 224)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
