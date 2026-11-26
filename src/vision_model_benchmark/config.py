from dataclasses import dataclass, field
from pydantic import BaseModel
from pathlib import Path
import yaml

from vision_model_benchmark.infrastructure.telemetry.config import TelemetryConfig


class AppConfig(BaseModel):
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    
def load_app_config(config_path: Path) -> AppConfig:
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("Invalid configuration format. Expected a dictionary.")
    
    return AppConfig.model_validate(
        {} if config is None else config)
   