import matplotlib.pyplot as plt
import numpy as np
import csv

commonsense_qa_errors = []
with open("data/benchmark/annotated/commonsense_qa.tsv", "r") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        if row["annotation"] != "-1" and row["annotation"] != '' and row["flag"] != "ERROR":
            commonsense_qa_errors.append(int(row["annotation"]))

openbookqa_errors = []
with open("data/benchmark/annotated/openbookqa.tsv", "r") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        if row["annotation"] != "-1" and row["annotation"] != '' and row["flag"] != "ERROR":
            openbookqa_errors.append(int(row["annotation"]))

qasc_errors = []
with open("data/benchmark/annotated/qasc.tsv", "r") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        if row["annotation"] != "-1" and row["annotation"] != '' and row["flag"] != "ERROR":
            qasc_errors.append(int(row["annotation"]))

StrategyQA_errors = []
with open("data/benchmark/annotated/StrategyQA.tsv", "r") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        if row["annotation"] != "-1" and row["annotation"] != '' and row["flag"] != "ERROR":
            StrategyQA_errors.append(int(row["annotation"]))

commonsense_qa_errors = np.array(commonsense_qa_errors)
openbookqa_errors = np.array(openbookqa_errors)
qasc_errors = np.array(qasc_errors)
StrategyQA_errors = np.array(StrategyQA_errors)

# Define bins from 0 to 9
bins = np.arange(0, 11) - 0.5

# Plot settings
plt.figure(figsize=(10, 6))
plt.grid(axis='x', linestyle='--', alpha=0.7)

# Define histogram plotting function with a unique style
def plot_hist(data, label, color, linestyle, marker):
    hist, _ = np.histogram(data, bins=bins, density=True)
    centers = (bins[:-1] + bins[1:]) / 2
    plt.plot(centers, hist, label=label, color=color, linestyle=linestyle, marker=marker, linewidth=2, markersize=6)

# Plot each dataset
plot_hist(commonsense_qa_errors, 'CommonsenseQA', '#1f77b4', '-', 'o')
plot_hist(openbookqa_errors, 'OpenBookQA', '#ff7f0e', '--', 's')
plot_hist(qasc_errors, 'QASC', '#2ca02c', '-.', 'D')
plot_hist(StrategyQA_errors, 'StrategyQA', '#d62728', ':', '^')

# Final adjustments
plt.xlabel('Step Error Position', fontsize=20)
plt.ylabel('Frequency', fontsize=20)
plt.xticks(np.arange(0, 10, 1), fontsize=16)
plt.yticks(fontsize=16)
plt.legend(frameon=True, fontsize=14)
plt.title('Distribution of Error Positions - Human', fontsize=22)
plt.tight_layout()
plt.savefig('plots/img/benchmark_error_steps.pdf', dpi=300)