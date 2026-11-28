from opentelemetry import metrics
from .contracts import EpochResult, EpochRecord

meter = metrics.get_meter(__name__)
gauge_epoch_loss = meter.create_gauge(
    name= "training.epoch.loss",
    unit= "1",
    description= "The loss value for the current epoch",
)

gauge_epoch_accuracy = meter.create_gauge(
    name= "training.epoch.accuracy",
    unit= "1",
    description= "The accuracy value for the current epoch",
)

gauge_epoch_throughput = meter.create_gauge(
    name= "training.epoch.throughput",
    unit= "samples/second",
    description= "The throughput value for the current epoch",
)

gauge_learning_rate = meter.create_gauge(
    name= "training.epoch.learning_rate",
    unit= "1",
    description= "The learning rate value for the current epoch",
)

counter_samples_processed = meter.create_counter(
    name= "training.samples.processed",
    unit= "samples",
    description= "The total number of samples processed during training",
)


def _record_result(
    result: EpochResult,
    *,
    phrase:str,
)-> None:
    atrributes = {
        "training.phrase": phrase,
    }
    
    gauge_epoch_loss.set(result.loss, attributes=atrributes)
    gauge_epoch_accuracy.set(result.num_correct, attributes=atrributes)
    gauge_epoch_throughput.set(result.throughput, attributes=atrributes)
    counter_samples_processed.add(result.num_samples, attributes=atrributes)
    
    
def record_epoch_metrics(
    record: EpochRecord,
)-> None:
    _record_result(record.train_result, phrase="train")
    _record_result(record.eval_result, phrase="eval")
    
    # Record learning rates for each parameter group
    for i, lr in enumerate(record.learning_rates):
        gauge_learning_rate.set(
            lr, 
            attributes={
                "training.phrase": "train",
                "training.param_group": str(i),
            }
        )