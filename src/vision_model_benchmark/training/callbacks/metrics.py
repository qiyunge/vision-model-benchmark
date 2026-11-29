from vision_model_benchmark.training.contracts import EpochRecord
from vision_model_benchmark.training.metrics import record_epoch_metrics

from .base import EpochCallback


class EpochMetricsCallback(EpochCallback):
    def on_epoch_end(self, record: EpochRecord) -> None:
        record_epoch_metrics(record)
