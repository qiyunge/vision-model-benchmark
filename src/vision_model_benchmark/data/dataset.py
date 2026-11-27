from collections.abc import Sequence
from pathlib import Path

from opentelemetry import trace
from PIL import Image
from torch.utils.data import Dataset

from .contracts import (
    DatasetBundle,
    DatasetManifest,
    DatasetSplits,
    ImageSample,
    ImageTransform,
    SampleRecord,
    TransformSpec,
)
from .transforms import create_transform

tracer = trace.get_tracer(__name__)


class ImageDataset(Dataset[ImageSample]):
    def __init__(
        self, root: Path, records: Sequence[SampleRecord], transform: ImageTransform
    ) -> None:
        self._records = records
        self._transform = transform
        self._root = root

    def __len__(self):
        return len(self._records)

    def __getitem__(self, index: int) -> ImageSample:
        record = self._records[index]
        with Image.open(self._root / record.path) as img:
            tensor = self._transform(img.convert("RGB"))
        return tensor, record.label


def build_datasets(
    manifest: DatasetManifest, splits: DatasetSplits, transform: TransformSpec
) -> DatasetBundle:

    with tracer.start_as_current_span("data.build_datasets"):
        train_transform = create_transform(transform, augment=True)
        val_transform = create_transform(transform, augment=False)
        test_transform = create_transform(transform, augment=False)

        train_dataset = ImageDataset(
            root=manifest.root, records=splits.train, transform=train_transform
        )
        val_dataset = ImageDataset(
            root=manifest.root, records=splits.val, transform=val_transform
        )
        test_dataset = ImageDataset(
            root=manifest.root, records=splits.test, transform=test_transform
        )

        return DatasetBundle(
            train=train_dataset,
            val=val_dataset,
            test=test_dataset,
            classes=manifest.classes,
        )
