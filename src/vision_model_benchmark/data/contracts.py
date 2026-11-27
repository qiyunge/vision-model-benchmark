import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

type ImageSample = tuple[Tensor, int]
type ImageTransform = Callable[[Image.Image], Tensor]
type ImageBatch = tuple[Tensor, Tensor]


@dataclass(frozen=True, slots=True)
class SampleRecord:
    path: str
    label: int


@dataclass(frozen=True)
class DatasetManifest:
    root: Path
    classes: tuple[str, ...]
    samples: tuple[SampleRecord, ...]


@dataclass(frozen=True)
class DatasetSplits:
    train: tuple[SampleRecord, ...]
    val: tuple[SampleRecord, ...]
    test: tuple[SampleRecord, ...]


@dataclass(frozen=True)
class DatasetBundle:
    train: Dataset[ImageSample]
    val: Dataset[ImageSample]
    test: Dataset[ImageSample]
    classes: tuple[str, ...]


@dataclass(frozen=True)
class DataLoaderBundle:
    train: DataLoader[ImageSample]
    val: DataLoader[ImageSample]
    test: DataLoader[ImageSample]


@dataclass(frozen=True)
class SplitSpec:
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    def __post_init__(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio

        if not math.isclose(total, 1.0):
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

        if not all(
            0.0 <= ratio <= 1.0
            for ratio in (self.train_ratio, self.val_ratio, self.test_ratio)
        ):
            raise ValueError("All ratios must be between 0.0 and 1.0")


@dataclass(frozen=True)
class TransformSpec:
    crop_size: int = 224
    resize_size: int = 224

    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    def __post_init__(self) -> None:
        if self.crop_size <= 0 or self.resize_size <= 0:
            raise ValueError("Image sizes must be positive")

        if self.crop_size > self.resize_size:
            raise ValueError("crop_size cannot be greater than resize_size")

        if any(s <= 0 for s in self.std):
            raise ValueError("std must be positive")


@dataclass(frozen=True)
class DataLoaderSpec:
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = False
    shuffle: bool = False
    drop_last: bool = False

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")


@dataclass(frozen=True)
class DataSpec:
    root: Path
    split_spec: SplitSpec = field(default_factory=SplitSpec)
    transform_spec: TransformSpec = field(default_factory=TransformSpec)
    loader_spec: DataLoaderSpec = field(default_factory=DataLoaderSpec)


@dataclass(frozen=True)
class DataBundle:
    loaders: DataLoaderBundle
    classes: tuple[str, ...]

    @property
    def num_classes(self) -> int:
        return len(self.classes)
