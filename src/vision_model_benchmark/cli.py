import argparse
from pathlib import Path
from vision_model_benchmark.training.contracts import TrainingResult
from vision_model_benchmark.experiment.config import load_experiment_config
from vision_model_benchmark.experiment.pipeline import run_experiment
def parse_args()-> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog='vision_model_benchmark',
        description='A benchmarking tool for vision models.',   
    )
    
    parser.add_argument(
        '--config',
        type=Path,
        required=True,
        help='Path to the experiment configuration file.',
    )
    
    return parser.parse_args()




def print_result(result: TrainingResult) -> None:
    print(
        f"{'Epoch':>5} "
        f"{'Train Loss':>12} "
        f"{'Train Acc':>10} "
        f"{'Val Loss':>12} "
        f"{'Val Acc':>10} "
        f"{'Samples/s':>12}"
    )

    for record in result.history:
        print(
            f"{record.epoch:>5} "
            f"{record.train_result.loss:>12.4f} "
            f"{record.train_result.accuracy:>10.2%} "
            f"{record.eval_result.loss:>12.4f} "
            f"{record.eval_result.accuracy:>10.2%} "
            f"{record.train_result.throughput:>12.2f}"
        )

    best = result.best_epoch

    print(f"\nBest epoch: {best.epoch}")
    print(f"Best validation loss: {best.eval_result.loss:.4f}")
    print(f"Validation accuracy: {best.eval_result.accuracy:.2%}")
    print(f"Total duration: {result.duration_seconds:.2f}s")
    
def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    result = run_experiment(config)
    print_result(result)