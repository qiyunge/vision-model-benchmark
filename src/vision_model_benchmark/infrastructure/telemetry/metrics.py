from opentelemetry import metrics
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    ConsoleMetricExporter,
    MetricReader,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource

from vision_model_benchmark.infrastructure.telemetry.config import MetricsConfig
from vision_model_benchmark.infrastructure.telemetry.runtime import MetricsRuntime


def configure_metrics(
    config: MetricsConfig, resource: Resource
) -> MetricsRuntime | None:
    if not config.enabled:
        return None

    readers: list[MetricReader] = []
    if config.exporter.console:
        readers.append(
            PeriodicExportingMetricReader(
                ConsoleMetricExporter(),
                export_interval_millis=config.export_interval_ms,
            )
        )

    if config.exporter.otlp:
        readers.append(
            PeriodicExportingMetricReader(
                OTLPMetricExporter(endpoint=config.exporter.otlp_endpoint),
                export_interval_millis=config.export_interval_ms,
            )
        )

    provider = MeterProvider(resource=resource, metric_readers=readers)
    metrics.set_meter_provider(provider)
    return MetricsRuntime(provider=provider)
