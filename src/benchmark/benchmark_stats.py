import os
import csv
import json
from collections import defaultdict
from argparse import ArgumentParser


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
    with open(output_path_json, "w") as fout:
        for b in benchmark_samples:
            human_annotation = str(b["annotation"])
            xfinder_accuracy = str(b["xfinder_accuracy"])
            model_name = str(b["model_name"])
            flag = str(b["flag"])
            if "ERROR" in flag:
                num_bad_instances += 1
                continue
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