from pathlib import Path
import logging

from vision_model_benchmark.config import load_app_config
from  vision_model_benchmark.infrastructure.telemetry import (configure_telemetry, 
                                                              )

logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)

def main():
    config = load_app_config(Path("configs/app.yaml"))
    telemetry_runtime = configure_telemetry(config.telemetry)
    
    try:
        logger.info("Application started")
        # Your application logic here
        
        logger.info("Application running...")
    except Exception as e:
        logger.exception("An error occurred: %s", e)
        raise
    finally:
        if telemetry_runtime is not None:
            telemetry_runtime.shutdown()
        logger.info("Application shutdown")
        
if __name__ == "__main__":
    main()