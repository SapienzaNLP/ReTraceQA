import os
import statistics
import jsonlines
import json
from argparse import ArgumentParser


def compute_stats(benchmark_samples):
    accuracies = []
    error_precisions = []
    num_bad_instances = 0

    for b in benchmark_samples:
        human_annotation = b["annotation"]
        xfinder_accuracy = b["xfinder_accuracy"]

        if "ERROR" in b["flag"]:
            num_bad_instances += 1
            continue

        ## compute trace-level accuracy.
        if (human_annotation == "-1" and xfinder_accuracy == 1) or (human_annotation != "-1" and xfinder_accuracy != 1):
            accuracies.append(1)
        else:
            accuracies.append(0)
        
        ## compute trace-level error detection.
        if human_annotation != "-1":
            if xfinder_accuracy != 1:
                error_precisions.append(1)
            else:
                error_precisions.append(0)

    accuracy = statistics.mean(accuracies) if accuracies else 0
    error_precision = statistics.mean(error_precisions) if error_precisions else 0

    return {
        "accuracy": round(accuracy, 4),
        "error_precision": round(error_precision, 4),
        "num_bad_instances": num_bad_instances,
        "percentage_bad": round(num_bad_instances / len(benchmark_samples) * 100, 2)
    }


def main(benchmark_file, output_dir):
    dataset_name = os.path.basename(benchmark_file).replace(".jsonl", "")
    with jsonlines.open(benchmark_file, "r") as reader:
        benchmark_samples = list(reader)

    dataset_output_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(dataset_output_dir, exist_ok=True)

    stats = compute_stats(benchmark_samples)

    out_file = os.path.join(dataset_output_dir, f"xfinder_stats.json")
    with open(out_file, "w") as fout:
        json.dump(stats, fout, indent=2)

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--benchmark_file", type=str, required=True, help="Path to the benchmark .jsonl file.")
    parser.add_argument("--output_dir", type=str, default="data/benchmark/models/stats", help="Path to store computed statistics.")
    args = parser.parse_args()
    main(args.benchmark_file, args.output_dir)
