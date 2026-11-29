from tqdm.auto import tqdm

from vision_model_benchmark.training.contracts import EpochRecord

from .base import BatchCallback, EpochCallback


class EpochProgressBarCallback(EpochCallback):
    def __init__(self, total_epochs: int):
        self.total_epochs = total_epochs

    def on_training_start(self) -> None:
        tqdm.write(f"Starting training for {self.total_epochs} epochs...")

    def on_epoch_start(self, epoch: int) -> None:
        tqdm.write(f"\nEpoch {epoch}/{self.total_epochs}")

    def on_epoch_end(self, record: EpochRecord) -> None:
        tqdm.write(
            f"Train Loss: {record.train_result.loss:.4f}, "
            f"Train Acc: {record.train_result.accuracy:.4f}, "
            f"Eval Loss: {record.eval_result.loss:.4f}, "
            f"Eval Acc: {record.eval_result.accuracy:.4f}"
        )


class BatchProgressBarCallback(BatchCallback):
    def on_start(self, num_batches: int) -> None:
        self.progress_bar = tqdm(
            total=num_batches,
            unit="batch",
            desc="Training",
            leave=False,
            dynamic_ncols=True,
        )

    def on_batch_end(self, batch: int) -> None:
        self.progress_bar.update(1)

    def on_end(self) -> None:
        self.progress_bar.close()
