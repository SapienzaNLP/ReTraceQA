import matplotlib.pyplot as plt
import seaborn as sns
import jsonlines
from argparse import ArgumentParser
from collections import defaultdict
import statistics


NAME_DATASET = {
    "commonsense_qa": "CommonsenseQA",
    "openbookqa": "OpenbookQA",
    "qasc": "QASC",
    "StrategyQA": "StrategyQA"
}


def populate_error_rates(input_file):

    error_rates = defaultdict(list)

    with jsonlines.open(input_file, "r") as reader:
        for row in reader:
            # we collect cases where final answer is correct and there is a step error
            # 

            if row["xfinder_accuracy"] == 1 and row["annotation"] != "-1":
                error = 1
            else:
                error = 0

            error_rates[row["model_name"].replace("-Instruct", "").replace("-instruct", "")].append(error)

    for k, v in error_rates.items():
        error_rates[k] = statistics.mean(v)

    # sort by error_rate
    return dict(sorted(error_rates.items(), key=lambda item: item[1], reverse=True))


def main(args):

    input_file = args.input_file

    benchmark_name = input_file.split("/")[-1].split(".jsonl")[0]

    # Apply a clean theme
    sns.set_theme(style="whitegrid")
    
    error_rates = populate_error_rates(input_file)

    # Set figure size and font scale
    plt.figure(figsize=(10, 6))
    sns.set_context("talk")

    # Create horizontal barplot
    sns.barplot(
        y=list(error_rates.keys()),
        x=list(error_rates.values()),
        palette="coolwarm"
    )

    # Labeling
    plt.xlabel("Process Error Rate (%)", fontsize=18)
    # plt.ylabel("Model", fontsize=12)
    plt.title(f"Process Error Rate in {NAME_DATASET[benchmark_name]}", fontsize=22, weight='bold')
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.tight_layout()
    ticks = plt.xticks()[0]  # Get current ticks
    plt.xticks(ticks, [f'{tick * 100:.0f}' for tick in ticks])  # Set new labels
    plt.savefig(f'plots/img/process_error_rate_{benchmark_name}.pdf', dpi=300)

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True, help="Path to the benchmark .jsonl file.")
    args = parser.parse_args()
    main(args)

