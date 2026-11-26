from dataclasses import dataclass
import logging

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk._logs import LoggerProvider


@dataclass(frozen=True)
class LoggingRuntime:
    provider:LoggerProvider
    handler:logging.Handler
    
    def shutdown(self):
        logging.getLogger().removeHandler(self.handler)
        self.handler.close()
        self.provider.shutdown()
        
@dataclass(frozen=True)
class MetricsRuntime:
    provider:MeterProvider
    
    def shutdown(self):
        self.provider.shutdown()

@dataclass(frozen=True)
class TracingRuntime:
    provider:TracerProvider
    
    def shutdown(self):
        self.provider.shutdown()
        

@dataclass(frozen=True)
class TelemetryRuntime:
    tracer_runtime:TracingRuntime | None
    meter_runtime:MetricsRuntime  | None
    logger_runtime:LoggingRuntime | None
    
    def shutdown(self) -> None:
        try:
            if self.meter_runtime is not None:
                self.meter_runtime.shutdown()
        finally:
            try:
                if self.tracer_runtime is not None:
                    self.tracer_runtime.shutdown()
            finally:
                if self.logger_runtime is not None:
                    self.logger_runtime.shutdown()