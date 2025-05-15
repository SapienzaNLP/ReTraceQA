import os
import re
import statistics
import jsonlines
import json
from argparse import ArgumentParser


def compute_stats(benchmark_samples, prediction_samples):
    accuracies = []
    error_recalls = []
    num_bad_instances = 0

    for b, c in zip(benchmark_samples, prediction_samples):
        human_annotation = str(b["annotation"])
        match = re.search(r"\\boxed\{(.*?)\}", c["response"]["body"]["choices"][0]["message"]["content"])
        prediction_annotation = match.group(1) if match else ""
    
        if "ERROR" in b["flag"]:
            num_bad_instances += 1
            continue

        ## compute trace-level accuracy.
        if (human_annotation == "-1" and prediction_annotation == "1") or (human_annotation != "-1" and prediction_annotation != "1"):
            accuracies.append(1)
        else:
            accuracies.append(0)
        
        ## compute trace-level error detection.
        if human_annotation != "-1":
            if prediction_annotation != "1":
                error_recalls.append(1)
            else:
                error_recalls.append(0)

    accuracy = statistics.mean(accuracies) if accuracies else 0
    error_recall = statistics.mean(error_recalls) if error_recalls else 0

    return {
        "accuracy": round(accuracy, 4),
        "error_recall": round(error_recall, 4),
        "num_bad_instances": num_bad_instances,
        "percentage_bad": round(num_bad_instances / len(benchmark_samples) * 100, 2)
    }


def main(benchmark_file, answer_extractor_file, output_dir):
    dataset_name = os.path.basename(benchmark_file).replace(".jsonl", "")
    with jsonlines.open(benchmark_file, "r") as reader:
        benchmark_samples = list(reader)
    with jsonlines.open(answer_extractor_file, "r") as reader:
        prediction_samples = list(reader)

    dataset_output_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(dataset_output_dir, exist_ok=True)

    stats = compute_stats(benchmark_samples, prediction_samples)

    out_file = os.path.join(dataset_output_dir, f"answer_extractor_stats.json")
    with open(out_file, "w") as fout:
        json.dump(stats, fout, indent=2)

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--benchmark_file", type=str, required=True, help="Path to the benchmark .jsonl file.")
    parser.add_argument("--answer_extractor_file", type=str, default="Path to the answer extractor output file.", help="Path to model outputs.")
    parser.add_argument("--output_dir", type=str, default="data/benchmark/models/stats", help="Path to store computed statistics.")
    args = parser.parse_args()
    main(args.benchmark_file, args.answer_extractor_file, args.output_dir)