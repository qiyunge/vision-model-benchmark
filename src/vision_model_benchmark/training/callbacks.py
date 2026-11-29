from .contracts import EpochRecord, TrainingResult
from .metrics import record_epoch_metrics
from tqdm.auto import tqdm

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
    def on_start(self,num_batches: int) -> None:
        """Called at the start of the engine."""
        pass
    
    def on_batch_start(self, batch: int) -> None:
        """Called at the start of each batch."""
        pass
    
    def on_batch_end(self, batch: int) -> None:
        pass
    
    def on_end(self) -> None:
        pass
    
    
class MetricsCallback(EpochCallback):
    def on_epoch_end(self, record: EpochRecord) -> None:
        record_epoch_metrics(record)
        
class EpochProgressBarCallback(EpochCallback):
    def  __init__(self,total_epochs: int):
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
        self.progress_bar = tqdm(total=num_batches, unit="batch", desc="Training", leave=False, dynamic_ncols=True)
    
    def on_batch_end(self, batch: int) -> None:
        self.progress_bar.update(1)
    
    def on_end(self) -> None:
        self.progress_bar.close()