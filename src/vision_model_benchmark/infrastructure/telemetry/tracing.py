from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import  (TraceIdRatioBased,
                                             ParentBased)
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

from vision_model_benchmark.infrastructure.telemetry.config import  TracingConfig


def configure_tracing(
    config:TracingConfig,
    resource: Resource
)->TracerProvider | None:
    
    if not config.enabled:
        return None
    
    provider = TracerProvider(resource=resource,
                              sampler= ParentBased(TraceIdRatioBased(config.sample_ratio)))
    
    if config.exporter.console:
        provider.add_span_processor(BatchSpanProcessor
                                    (ConsoleSpanExporter()))
        
    if config.exporter.otlp:
        provider.add_span_processor(BatchSpanProcessor
                                    (OTLPSpanExporter(endpoint=config.exporter.otlp_endpoint)))
        
    trace.set_tracer_provider(provider)
    return provider