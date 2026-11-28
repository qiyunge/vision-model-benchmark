from time import perf_counter
import logging

from matplotlib.pylab import record
import torch
from torch import nn
from torch.utils.data import DataLoader
from opentelemetry import trace

from vision_model_benchmark.models.contracts import TrainingMode
from vision_model_benchmark.training.contracts import LossSpec, Precision
from vision_model_benchmark.training.contracts import OptimizerSpec
from vision_model_benchmark.training.contracts import TrainingSpec

from vision_model_benchmark.training.contracts import SchedulerSpec
from vision_model_benchmark.training.metrics import record_epoch_metrics
from vision_model_benchmark.training.optimizer import build_optimizer
from vision_model_benchmark.training.precision import build_grad_scaler
from vision_model_benchmark.training.scheduler import build_scheduler, step_scheduler
from vision_model_benchmark.training.loss import build_loss
from .contracts import TrainingResult, EpochRecord, EpochResult
from .engine import train_epoch, evaluate_epoch



tracer = trace.get_tracer(__name__)
logger = logging.getLogger(__name__)

class Trainer:
    def __init__(
        self,
        model: nn.Module,
        *,
        num_classes: int,
        mode:TrainingMode,
        device: torch.device,
        training_spec: TrainingSpec,
        optimizer_spec: OptimizerSpec,
        scheduler_spec: SchedulerSpec,
        loss_spec: LossSpec,
    )-> None:
        self.device = device
        self.mode = mode
        self.spec = training_spec
        
        self.model = model.to(device)
        self.optimizer = build_optimizer(self.model,optimizer_spec)
        
        self.scheduler = build_scheduler(self.optimizer, scheduler_spec,epochs=training_spec.epochs)
        
        self.criterion = build_loss(loss_spec, num_classes=num_classes).to(device)
        self.scaler = build_grad_scaler(training_spec.precision,device)
        
    def fit(self,
            train_dataloader: DataLoader,
            val_dataloader: DataLoader,
            *,
            eval_precision: Precision = Precision.FP32
            ) -> TrainingResult:
        
        history: list[EpochRecord] = []
        with tracer.start_as_current_span("training.fit") as span:
            span.set_attributes({
                "training.epochs": self.spec.epochs,
                "training.mode": self.mode.value,
                "training.precision": self.spec.precision.value,
                "training.device": self.device.type,
            })
            
            start = perf_counter()
            
            for epoch in range(1, self.spec.epochs + 1):
                record = self._run_epoch(
                    epoch=epoch,
                    train_dataloader=train_dataloader,
                    val_dataloader=val_dataloader,
                    eval_precision=eval_precision
                )
                
                history.append(record)
                record_epoch_metrics(record)
                
                
                
            result = TrainingResult(
                history=tuple(history),
                duration_seconds=perf_counter() - start
            )
            logger.info("Training completed")
            return result
            
                    
    def _run_epoch(self, epoch:int,
                    train_dataloader: DataLoader,
                    val_dataloader: DataLoader,
                    eval_precision: Precision = Precision.FP32
            ) -> EpochRecord:
        with tracer.start_as_current_span("training.epoch") as span:
            span.set_attribute("training.epoch", epoch)
            
            learning_rates = tuple(float(group["lr"]) for group in self.optimizer.param_groups)
            train_result = train_epoch(
                                    model=self.model,
                                    dataloader=train_dataloader,
                                    criterion=self.criterion,
                                    optimizer=self.optimizer,
                                    device=self.device,
                                    mode=self.mode,
                                    precision=self.spec.precision,
                                    scaler=self.scaler,
                                    max_grad_norm=self.spec.max_grad_norm
                                )
                                
            eval_result = evaluate_epoch(
                model=self.model,
                dataloader=val_dataloader,
                criterion=self.criterion,
                device=self.device,
                precision=eval_precision
            )
            
            step_scheduler(self.scheduler, val_loss=eval_result.loss)

            record = EpochRecord(
                epoch=epoch,
                train_result=train_result,
                eval_result=eval_result,
                learning_rates=learning_rates
            )
            
            return record