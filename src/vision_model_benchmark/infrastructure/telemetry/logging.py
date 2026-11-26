
import logging

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
from opentelemetry._logs import set_logger_provider
from opentelemetry.sdk._logs.export import (BatchLogRecordProcessor, 
                                            ConsoleLogRecordExporter,
                                    )
from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter


from vision_model_benchmark.infrastructure.telemetry.config import LoggingConfig
from vision_model_benchmark.infrastructure.telemetry.runtime import LoggingRuntime


def configure_logging(
    config: LoggingConfig,
    resource: Resource
)->LoggingRuntime | None:
    if not config.enabled:
        return None
    
    provider = LoggerProvider(resource=resource)
    if config.exporter.console:
        provider.add_log_record_processor(
            BatchLogRecordProcessor(ConsoleLogRecordExporter())
        )
        
    if config.exporter.otlp:
        provider.add_log_record_processor(
            BatchLogRecordProcessor(
                OTLPLogExporter(endpoint=config.exporter.otlp_endpoint)
            )
        )
    
    set_logger_provider(provider)
    
    handler = LoggingHandler(
        level=config.level,
        logger_provider=provider,
    )
    
    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    root_logger.setLevel(config.level)
    
    return LoggingRuntime(provider=provider, handler=handler)