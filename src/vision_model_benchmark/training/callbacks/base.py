from vision_model_benchmark.training.contracts import EpochRecord, TrainingResult


class EpochCallback:
    def on_epoch_start(self, epoch: int) -> None:
        """Called at the start of each epoch."""
        pass

    def on_epoch_end(self, record: EpochRecord) -> None:
        """Called at the end of each epoch."""
        pass

    def on_training_start(self) -> None:
        """Called at the start of training."""
        pass

    def on_training_end(self, result: TrainingResult) -> None:
        """Called at the end of training."""
        pass


class BatchCallback:
    def on_start(self, num_batches: int) -> None:
        """Called at the start of the engine."""
        pass

    def on_batch_start(self, batch: int) -> None:
        """Called at the start of each batch."""
        pass

    def on_batch_end(self, batch: int) -> None:
        pass

    def on_end(self) -> None:
        pass
