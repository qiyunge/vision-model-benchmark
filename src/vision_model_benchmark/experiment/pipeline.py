from opentelemetry import trace

from vision_model_benchmark.models.factory import build_model
from vision_model_benchmark.training.contracts import TrainingResult
from vision_model_benchmark.training.metrics import record_epoch_metrics
from vision_model_benchmark.data.pipeline import build_data
from vision_model_benchmark.training.trainer import Trainer
from vision_model_benchmark.training.callbacks import EpochProgressBarCallback, MetricsCallback, BatchProgressBarCallback

from .config import ExperimentConfig
from .runtime import ExperimentRuntime, initialize_experiment_runtime


tracer = trace.get_tracer(__name__)

def run_experiment(
    config: ExperimentConfig)->TrainingResult:
    with tracer.start_as_current_span("experiment.run") as span:
        span.set_attributes(
            {
                "experiment.name": config.name,
                "experiment.data.path": str(config.data.root),
                "experiment.seed": config.seed,
                "experiment.device": config.device,
            }
        )

        runtime = initialize_experiment_runtime(config)
        data_bundle = build_data(config.data)
        model = build_model(config.model, num_classes=len(data_bundle.classes))
        
        trainer = Trainer(model,
                        num_classes=len(data_bundle.classes),
                        mode=config.model.training_mode,
                        device=runtime.device,
                        training_spec=config.training,
                        optimizer_spec=config.optimizer,
                        scheduler_spec=config.scheduler,
                        loss_spec=config.loss,
                        epoch_callbacks=[EpochProgressBarCallback(total_epochs=config.training.epochs), 
                                   MetricsCallback()]
                        ,
                        batch_training_callbacks=[BatchProgressBarCallback()],
                        batch_evaluation_callbacks=[BatchProgressBarCallback()]
        )
        result = trainer.fit(
            data_bundle.loaders.train,
            data_bundle.loaders.val,
        )
        
        return result