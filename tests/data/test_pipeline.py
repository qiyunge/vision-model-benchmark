from pathlib import Path

import pytest
import torch
from PIL import Image

from vision_model_benchmark.data.contracts import (
    DataLoaderSpec,
    DataSpec,
    SplitSpec,
    TransformSpec,
)
from vision_model_benchmark.data.pipeline import build_data


@pytest.fixture
def image_root(tmp_path) -> Path:
    for class_name in ["cat", "dog"]:
        class_dir = tmp_path / class_name
        class_dir.mkdir()

        for i in range(20):
            image = Image.new(
                "RGB", (256, 256), color=(i * 50 % 256, i * 50 % 256, i * 50 % 256)
            )
            image.save(class_dir / f"image_{i}.jpg")

    return tmp_path


def test_build_data(image_root):

    spec = DataSpec(
        root=image_root,
        split_spec=SplitSpec(train_ratio=0.7, val_ratio=0.2, test_ratio=0.1),
        transform_spec=TransformSpec(),
        loader_spec=DataLoaderSpec(batch_size=4, shuffle=True),
    )

    data = build_data(spec)

    assert data.num_classes == 2
    assert data.classes == ("cat", "dog")

    loaders = data.loaders
    assert len(loaders.train.dataset) == 28
    assert len(loaders.val.dataset) == 8
    assert len(loaders.test.dataset) == 4

    for loader in [loaders.train, loaders.val, loaders.test]:
        for images, labels in loader:
            assert images.shape == (4, 3, 224, 224)
            assert labels.shape == (4,)

            assert images.dtype == torch.float32
            assert labels.dtype == torch.int64

            assert torch.isfinite(images).all()

            assert (labels >= 0).all()
            assert (labels < data.num_classes).all()
