import os
import statistics
import jsonlines
import json
import re
from argparse import ArgumentParser
from collections import defaultdict


def compute_stats(benchmark_samples, prediction_samples, prediction_file):
    accuracies, error_precisions, corrects, errors = [], [], [], []
    num_bad_instances = 0

    for b, c in zip(benchmark_samples, prediction_samples):
        human_annotation = str(b["annotation"])
        if "o1-mini" in prediction_file or "4o" in prediction_file:
            match = re.search(r"\\boxed\{(.*?)\}", c["response"]["body"]["choices"][0]["message"]["content"])
            prediction_annotation = match.group(1) if match else ""
        elif "deepseek-reasoner" in prediction_file:
            match = re.search(r"\\boxed\{(.*?)\}", c["choices"][0]["message"]["content"])
            prediction_annotation = match.group(1) if match else ""
        else:
            prediction_annotation = c.get("prediction", "")

        if "ERROR" in b["flag"]:
            num_bad_instances += 1
            continue

        ## compute corrects and errors for F1-score.
        if human_annotation == prediction_annotation:
            if human_annotation == "-1" and prediction_annotation == "-1":
                corrects.append(1)
            if human_annotation != "-1" and prediction_annotation != "-1":
                errors.append(1)
        else:
            if human_annotation == "-1":
                corrects.append(0)
            else:
                errors.append(0)
        
        ## compute trace-level accuracy.
        if (human_annotation == "-1" and prediction_annotation == "-1") or (human_annotation != "-1" and prediction_annotation != "-1"):
            accuracies.append(1)
        else:
            accuracies.append(0)

        ## compute trace-level error detection.
        if human_annotation != "-1":
            if prediction_annotation != "-1":
                error_precisions.append(1)
            else:
                error_precisions.append(0)


    corrects = statistics.mean(corrects) if corrects else 0
    errors = statistics.mean(errors) if errors else 0
    f1_score = (2 * corrects * errors) / (corrects + errors) if (corrects + errors) > 0 else 0
    accuracy = statistics.mean(accuracies) if accuracies else 0
    error_precision = statistics.mean(error_precisions) if error_precisions else 0

    return {
        "corrects": round(corrects, 4),
        "errors": round(errors, 4),
        "f1_score": round(f1_score, 4),
        "accuracy": round(accuracy, 4),
        "error_precision": round(error_precision, 4),
        "num_bad_instances": num_bad_instances,
        "percentage_bad": round(num_bad_instances / len(benchmark_samples) * 100, 2)
    }


def mean_stats(list_of_stats):
    keys = ["corrects", "errors", "f1_score", "accuracy"]
    averaged = {}
    for key in keys:
        averaged[key] = round(statistics.mean(s[key] for s in list_of_stats), 4)
    averaged["num_models"] = len(list_of_stats)
    return averaged


def main(benchmark_file, models_output_dir, output_dir):
    dataset_name = os.path.basename(benchmark_file).replace(".jsonl", "")
    with jsonlines.open(benchmark_file, "r") as reader:
        benchmark_samples = list(reader)

    dataset_output_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(dataset_output_dir, exist_ok=True)

    role_aggregate_stats = defaultdict(list)

    for model_name in os.listdir(models_output_dir):
        model_path = os.path.join(models_output_dir, model_name)
        if not os.path.isdir(model_path):
            continue

        for role in ["critic", "judge", "prm"]:
            role_path = os.path.join(model_path, role)
            if not os.path.isdir(role_path):
                continue

            results = {}
            for file in os.listdir(role_path):
                if dataset_name not in file:
                    continue
                file_path = os.path.join(role_path, file)
                with jsonlines.open(file_path, "r") as f:
                    prediction_samples = list(f)

                stats = compute_stats(benchmark_samples, prediction_samples, file_path)
                results[file] = stats
                role_aggregate_stats[role].append(stats)

                print(f"Processed {file} ({model_name}/{role})")

            # Save this model's results for the role
            out_file = os.path.join(dataset_output_dir, f"{model_name}_{role}_stats.json")
            with open(out_file, "w") as fout:
                json.dump(results, fout, indent=2)
            print(f"Saved stats to {out_file}")

    # Save averaged statistics across models for each role
    for role, stats_list in role_aggregate_stats.items():
        avg_stats = mean_stats(stats_list)
        avg_file = os.path.join(dataset_output_dir, f"average_{role}_stats.json")
        with open(avg_file, "w") as f:
            json.dump(avg_stats, f, indent=2)
        print(f"Saved average stats for {role} to {avg_file}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--benchmark_file", type=str, required=True, help="Path to the benchmark .jsonl file.")
    parser.add_argument("--models_output_dir", type=str, default="data/benchmark/models/outputs", help="Path to model outputs.")
    parser.add_argument("--output_dir", type=str, default="data/benchmark/models/stats", help="Path to store computed statistics.")
    args = parser.parse_args()
    main(args.benchmark_file, args.models_output_dir, args.output_dir)
