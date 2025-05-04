import csv
import statistics
import jsonlines
from argparse import ArgumentParser
import re


def compute_stats(
    benchmark_file: str,
    prediction_file: str,
    limit_samples: int = None,
):
    
    # Load the benchmark file as a TSV
    benchmark_samples = []
    with open(benchmark_file, "r") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            benchmark_samples.append(row)

    # Load the critic file as a JSONLines
    prediction_samples = []
    with jsonlines.open(prediction_file, "r") as f:
        for row in f:
            prediction_samples.append(row)
    
    accuracies = []
    corrects = []
    errors = []
    num_bad_instances= 0
    for i, (b, c) in enumerate(zip(benchmark_samples, prediction_samples)):
        if i == limit_samples:
            break
        human_annotation = str(b["annotation"])
        if "o1" in prediction_file:
            match = re.search(r"\\boxed\{(.*?)\}", c["response"]["body"]["choices"][0]["message"]["content"])
            prediction_annotation = match.group(1) if match else ""
        elif "deepseek" in prediction_file:
            match = re.search(r"\\boxed\{(.*?)\}", c["choices"][0]["message"]["content"])
            prediction_annotation = match.group(1) if match else ""
        else:
            prediction_annotation = c["prediction"]
        if "ERROR" in b["flag"]:
            num_bad_instances += 1
            continue
        if human_annotation == prediction_annotation:
            accuracies.append(1)
            if human_annotation == "-1" and prediction_annotation == "-1":
                corrects.append(1)
            if human_annotation != "-1" and prediction_annotation != "-1":
                errors.append(1)
        else:
            accuracies.append(0)
            if human_annotation == "-1":
                corrects.append(0)
            else:
                errors.append(0)
            
    precision = statistics.mean(corrects) if corrects else 0
    recall = statistics.mean(errors) if errors else 0
    f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"Corrects: {precision:.2f}")
    print(f"Errors: {recall:.2f}")
    print(f"F1 Score: {f1_score:.2f}")
    print(f"Accuracy: {statistics.mean(accuracies):.2f}")
    print(f"Number bad instances: {num_bad_instances}")
    print(f'Percentage of bad instances: {num_bad_instances / len(benchmark_samples) * 100:.2f}%')

if __name__ == "__main__":
    parser = ArgumentParser(description="Create batches for GPT APIs.")
    parser.add_argument("--benchmark_file", type=str, required=True, help="Path containing the input data.")
    parser.add_argument("--prediction_file", type=str, required=True, help="Path containing the prediction data.")
    parser.add_argument("--limit_samples", type=int, default=None, help="Sample limit.")
    args = parser.parse_args()
    compute_stats(**vars(args))