from pydantic import BaseModel,Field


class ExporterConfig(BaseModel):
    console: bool = True
    otlp: bool = False
    otlp_endpoint: str = "http://localhost:4317"
    

class TracingConfig(BaseModel):
    enabled: bool = True
    sample_ratio : float = 1.0
    exporter: ExporterConfig = Field(default_factory=ExporterConfig)
    

class MetricsConfig(BaseModel):
    enabled: bool = True
    export_interval_ms: int = 5000
    exporter: ExporterConfig = Field(default_factory=ExporterConfig)

class LoggingConfig(BaseModel):
    enabled: bool = True
    level:str = "INFO"
    exporter: ExporterConfig = Field(default_factory=ExporterConfig)    

class TelemetryConfig(BaseModel):
    enabled: bool = True
    service_name: str = "vision_model_benchmark"
    
    tracing: TracingConfig = Field(default_factory=TracingConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    