from opentelemetry.sdk.resources import Resource

from vision_model_benchmark.infrastructure.telemetry.config import TelemetryConfig
from vision_model_benchmark.infrastructure.telemetry.logging import configure_logging
from vision_model_benchmark.infrastructure.telemetry.metrics import configure_metrics
from vision_model_benchmark.infrastructure.telemetry.runtime import TelemetryRuntime
from vision_model_benchmark.infrastructure.telemetry.tracing import configure_tracing


def configure_telemetry(
    config: TelemetryConfig,
) -> TelemetryRuntime | None:

    if not config.enabled:
        return None

    resource = Resource.create(
        {
            "service.name": config.service_name,
        }
    )

    return TelemetryRuntime(
        tracer_runtime=configure_tracing(config.tracing, resource),
        meter_runtime=configure_metrics(config.metrics, resource),
        logger_runtime=configure_logging(config.logging, resource),
    )
