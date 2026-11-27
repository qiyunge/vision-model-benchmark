from opentelemetry import trace
from torch.utils.data import DataLoader, Dataset

from .contracts import (
    DataLoaderBundle,
    DataLoaderSpec,
    DatasetBundle,
    ImageSample,
)

tracer = trace.get_tracer(__name__)


def create_loader(
    dataset: Dataset[ImageSample], spec: DataLoaderSpec
) -> DataLoader[ImageSample]:
    with tracer.start_as_current_span("create_loader"):
        return DataLoader(
            dataset,
            batch_size=spec.batch_size,
            shuffle=spec.shuffle,
            num_workers=spec.num_workers,
            pin_memory=spec.pin_memory,
            drop_last=spec.drop_last,
        )


def build_loaders(datasets: DatasetBundle, spec: DataLoaderSpec) -> DataLoaderBundle:
    with tracer.start_as_current_span("build_loaders"):
        train_loader = create_loader(datasets.train, spec)
        val_loader = create_loader(datasets.val, spec)
        test_loader = create_loader(datasets.test, spec)

        data_loaders = DataLoaderBundle(
            train=train_loader,
            val=val_loader,
            test=test_loader,
        )

        return data_loaders
       