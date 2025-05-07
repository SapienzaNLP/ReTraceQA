import os
import re
import csv
import json
import statistics
from collections import defaultdict
from argparse import ArgumentParser

def compute_number_of_steps(model_output: str):
    steps = []
    pattern = r"<paragraph_(\d+)> (.*?) </paragraph_\1>"
    matches = re.finditer(pattern, model_output, re.DOTALL)
    for match in matches:
        steps.append(match.group(2))
    return len(steps)

def compute_stats(
    benchmark_file: str,
    output_dir: str,
):
    
    # Load the benchmark file as a TSV
    benchmark_samples = []
    with open(benchmark_file, "r") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            benchmark_samples.append(row)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    dataset_name = benchmark_file.split("/")[-1].split(".")[0]
    output_path_json = f"{output_dir}/{dataset_name}_stats.json"
    
    global_stats = defaultdict(int)
    model_stats = defaultdict(dict)
    model_num_samples = defaultdict(int)
    num_bad_instances = 0
    num_correct = 0
    num_incorrect = 0
    correct_number_of_steps = []
    incorrect_number_of_steps = []
    with open(output_path_json, "w") as fout:
        for b in benchmark_samples:
            human_annotation = str(b["annotation"])
            xfinder_accuracy = str(b["xfinder_accuracy"])
            model_name = str(b["model_name"])
            flag = str(b["flag"])
            if "ERROR" in flag:
                num_bad_instances += 1
                continue
            ## check if solution reaches the correct answer
            if xfinder_accuracy == "1":
                num_correct += 1
                correct_number_of_steps.append(compute_number_of_steps(b["model_output"]))
            else:
                num_incorrect += 1
                incorrect_number_of_steps.append(compute_number_of_steps(b["model_output"]))
            ## compute global and single model statistics 
            if xfinder_accuracy == "1" and human_annotation == "-1":
                global_stats["correct_reasoning_correct_answer"] += 1
                model_stats[model_name]["correct_reasoning_correct_answer"] = (
                    model_stats[model_name].get("correct_reasoning_correct_answer", 0) + 1
                )
            elif (xfinder_accuracy == "0" and human_annotation == "-1"):
                global_stats["correct_reasoning_incorrect_answer"] += 1
                model_stats[model_name]["correct_reasoning_incorrect_answer"] = (
                    model_stats[model_name].get("correct_reasoning_incorrect_answer", 0) + 1
                )
            elif xfinder_accuracy == "1" and human_annotation != "-1":
                global_stats["incorrect_reasoning_correct_answer"] += 1
                model_stats[model_name]["incorrect_reasoning_correct_answer"] = (
                    model_stats[model_name].get("incorrect_reasoning_correct_answer", 0) + 1
                )
            elif xfinder_accuracy == "0" and human_annotation != "-1":
                global_stats["incorrect_reasoning_incorrect_answer"] += 1
                model_stats[model_name]["incorrect_reasoning_incorrect_answer"] = (
                    model_stats[model_name].get("incorrect_reasoning_incorrect_answer", 0) + 1
                )
            model_num_samples[model_name] += 1

        
        for k, v in global_stats.items():
            global_stats[k] = v / (len(benchmark_samples) - num_bad_instances) * 100
        global_stats["num_bad_instances"] = num_bad_instances
        global_stats["percentage_bad_instances"] = num_bad_instances / len(benchmark_samples) * 100
        global_stats["num_correct"] = num_correct
        global_stats["percentage_correct_instances"] = num_correct / (len(benchmark_samples) - num_bad_instances) * 100
        global_stats["num_incorrect"] = num_incorrect
        global_stats["percentage_incorrect_instances"] = num_incorrect / (len(benchmark_samples) - num_bad_instances) * 100
        global_stats["avg_number_of_correct_steps"] = statistics.mean(correct_number_of_steps) if correct_number_of_steps else 0
        global_stats["avg_number_of_incorrect_steps"] = statistics.mean(incorrect_number_of_steps) if incorrect_number_of_steps else 0
        global_stats["percentage_of_instances_with_at_least_3_correct_steps"] = len([1 for c in correct_number_of_steps if c >= 3]) / (len(benchmark_samples) - num_bad_instances) * 100
        global_stats["percentage_of_instances_with_at_least_3_incorrect_steps"] = len([1 for c in incorrect_number_of_steps if c >= 3]) / (len(benchmark_samples) - num_bad_instances) * 100
        global_stats["percentage_of_instances_with_at_least_5_correct_steps"] = len([1 for c in correct_number_of_steps if c >= 5]) / (len(benchmark_samples) - num_bad_instances) * 100
        global_stats["percentage_of_instances_with_at_least_5_incorrect_steps"] = len([1 for c in incorrect_number_of_steps if c >= 5]) / (len(benchmark_samples) - num_bad_instances) * 100
        global_stats["percentage_of_instances_with_at_least_10_correct_steps"] = len([1 for c in correct_number_of_steps if c >= 10]) / (len(benchmark_samples) - num_bad_instances) * 100
        global_stats["percentage_of_instances_with_at_least_10_incorrect_steps"] = len([1 for c in incorrect_number_of_steps if c >= 10]) / (len(benchmark_samples) - num_bad_instances) * 100

        for model_name, stat in model_stats.items():
            for stat_name, stat_value in stat.items():
                model_stats[model_name][stat_name] = stat_value / (model_num_samples[model_name]) * 100
        
        for model_name, num_samples in model_num_samples.items():
            model_stats[model_name]["num_samples"] = num_samples

        json.dump({"global_stats": global_stats, "model_stats": model_stats}, fout, indent=4)


if __name__ == "__main__":
    parser = ArgumentParser(description="Compute benchmark statistics.")
    parser.add_argument("--benchmark_file", type=str, required=True, help="Path containing the input data.")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to the output file.")
    args = parser.parse_args()
    compute_stats(**vars(args))