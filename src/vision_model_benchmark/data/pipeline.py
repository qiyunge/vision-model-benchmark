from opentelemetry import trace

from vision_model_benchmark.data.contracts import DataBundle, DataSpec
from vision_model_benchmark.data.dataset import build_datasets
from vision_model_benchmark.data.discovery import discover_dataset
from vision_model_benchmark.data.loader import build_loaders
from vision_model_benchmark.data.split import create_splits

tracer = trace.get_tracer(__name__)


def build_data(spec: DataSpec) -> DataBundle:
    with tracer.start_as_current_span("data.build") as span:
        manifest = discover_dataset(spec.root)
        splits = create_splits(manifest, spec.split_spec)

        datasets = build_datasets(manifest, splits, spec.transform_spec)
        loaders = build_loaders(datasets, spec.loader_spec)

        span.set_attribute("data.num_classes", len(manifest.classes))
        span.set_attribute("data.num_samples", len(manifest.samples))
        span.set_attribute("data.train.size", len(splits.train))
        span.set_attribute("data.val.size", len(splits.val))
        span.set_attribute("data.test.size", len(splits.test))

        return DataBundle(loaders=loaders, classes=datasets.classes)
