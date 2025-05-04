import os
import re
import csv
import jsonlines
from argparse import ArgumentParser


def critic_human_accuracy(
    benchmark_file: str,
    critic_file: str,
    output_dir: str,
):
    
    # Load the benchmark file as a TSV
    benchmark_samples = []
    with open(benchmark_file, "r") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            benchmark_samples.append(row)

    # Load the critic file as a JSONLines
    critic_samples = []
    with jsonlines.open(critic_file, "r") as f:
        for row in f:
            critic_samples.append(row)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_path_tsv = f"{output_dir}/critic_human_assessment.tsv"

    with open(output_path_tsv, "w") as fout:
        fieldnames = list(benchmark_samples[0].keys()) + ["critic_annotation"]
        writer = csv.DictWriter(fout, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for b, c in zip(benchmark_samples, critic_samples):
            human_annotation = str(b["annotation"])
            match = re.search(r"\\boxed\{(.*?)\}", c["response"]["body"]["choices"][0]["message"]["content"])
            critic_annotation = match.group(1) if match else ""
            if human_annotation != critic_annotation and "ERROR" not in b['']:
                writer.writerow({**b, "critic_annotation": critic_annotation})

if __name__ == "__main__":
    parser = ArgumentParser(description="Create batches for GPT APIs.")
    parser.add_argument("--benchmark_file", type=str, required=True, help="")
    parser.add_argument("--critic_file", type=str, required=True, help="")
    parser.add_argument("--output_dir", type=str, required=True, help="")
    args = parser.parse_args()
    critic_human_accuracy(**vars(args))