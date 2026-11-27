import logging
from pathlib import Path

from opentelemetry import metrics, trace
from torchvision.datasets import ImageFolder

from .contracts import DatasetManifest, SampleRecord

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)
meter = metrics.get_meter(__name__)

discovery_duration = meter.create_histogram(
    name="dataset.discovery.duration",
    unit="s",
    description="Duration of dataset discovery in seconds",
)

discovery_count = meter.create_counter(
    name="dataset.discovery.count",
    unit="{operation}",
    description="Number of dataset discovery operations",
)


def discover_dataset(root: Path) -> DatasetManifest:

    with tracer.start_as_current_span("data.discovery") as span:
        span.set_attribute("dataset.root", str(root))

        dataset = ImageFolder(root)

        samples = tuple(
            SampleRecord(path=Path(path).relative_to(root).as_posix(), label=label)
            for path, label in dataset.samples
        )

        manifest = DatasetManifest(
            root=root, classes=tuple(dataset.classes), samples=samples
        )

        span.set_attribute("data.classes.count", len(manifest.classes))
        span.set_attribute("data.samples.count", len(manifest.samples))

        return manifest
