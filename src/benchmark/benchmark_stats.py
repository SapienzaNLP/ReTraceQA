import os
import csv
import json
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
    
    correct_reasoning_correct_answer = 0
    correct_reasoning_incorrect_answer = 0
    incorrect_reasoning_correct_answer = 0
    incorrect_reasoning_incorrect_answer = 0
    num_bad_instances = 0
    with open(output_path_json, "w") as fout:
        for b in benchmark_samples:
            human_annotation = str(b["annotation"])
            xfinder_accuracy = str(b["xfinder_accuracy"])
            flag = str(b["flag"])
            if "ERROR" in flag:
                num_bad_instances += 1
                continue
            if xfinder_accuracy == "1" and human_annotation == "-1":
                correct_reasoning_correct_answer += 1
            elif (xfinder_accuracy == "0" and human_annotation == "-1"):
                correct_reasoning_incorrect_answer += 1
            elif xfinder_accuracy == "1" and human_annotation != "-1":
                incorrect_reasoning_correct_answer += 1
            elif xfinder_accuracy == "0" and human_annotation != "-1":
                incorrect_reasoning_incorrect_answer += 1

        correct_reasoning_correct_answer = (correct_reasoning_correct_answer / (len(benchmark_samples) - num_bad_instances)) * 100
        correct_reasoning_incorrect_answer = (correct_reasoning_incorrect_answer / (len(benchmark_samples) - num_bad_instances)) * 100
        incorrect_reasoning_correct_answer = (incorrect_reasoning_correct_answer / (len(benchmark_samples) - num_bad_instances)) * 100
        incorrect_reasoning_incorrect_answer = (incorrect_reasoning_incorrect_answer / (len(benchmark_samples) - num_bad_instances)) * 100

        stats = {
            "correct_reasoning_correct_answer": correct_reasoning_correct_answer,
            "correct_reasoning_incorrect_answer": correct_reasoning_incorrect_answer,
            "incorrect_reasoning_correct_answer": incorrect_reasoning_correct_answer,
            "incorrect_reasoning_incorrect_answer": incorrect_reasoning_incorrect_answer,
            "num_bad_instances": num_bad_instances,
            "percentage_bad_instances": num_bad_instances / len(benchmark_samples) * 100,
        }
        fout.write(json.dumps(stats, indent=4))

if __name__ == "__main__":
    parser = ArgumentParser(description="Create batches for GPT APIs.")
    parser.add_argument("--benchmark_file", type=str, required=True, help="Path containing the input data.")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to the output file.")
    args = parser.parse_args()
    compute_stats(**vars(args))