import matplotlib.pyplot as plt
import numpy as np
import csv
import jsonlines
import re

commonsense_qa_errors = []
with jsonlines.open("/home/francesco/llm-reasoning-verifier/data/benchmark/models/outputs/o1-mini/judge/output_batch_api_data_commonsense_qa_range_0_1136_model_o1-mini.jsonl", "r") as reader:
    for row in reader:
        match = re.search(r"\\boxed\{(.*?)\}", row["response"]["body"]["choices"][0]["message"]["content"])
        annotation = match.group(1) if match else ""
        if annotation != "-1" and annotation != '':
            commonsense_qa_errors.append(int(annotation))

openbookqa_errors = []
with jsonlines.open("/home/francesco/llm-reasoning-verifier/data/benchmark/models/outputs/o1-mini/judge/output_batch_api_data_openbookqa_range_0_447_model_o1-mini.jsonl", "r") as reader:
    for row in reader:
        match = re.search(r"\\boxed\{(.*?)\}", row["response"]["body"]["choices"][0]["message"]["content"])
        annotation = match.group(1) if match else ""
        if annotation != "-1" and annotation != '':
            openbookqa_errors.append(int(annotation))

qasc_errors = []
with jsonlines.open("/home/francesco/llm-reasoning-verifier/data/benchmark/models/outputs/o1-mini/judge/output_batch_api_data_qasc_range_0_509_model_o1-mini.jsonl", "r") as reader:
    for row in reader:
        match = re.search(r"\\boxed\{(.*?)\}", row["response"]["body"]["choices"][0]["message"]["content"])
        annotation = match.group(1) if match else ""
        if annotation != "-1" and annotation != '':
            qasc_errors.append(int(annotation))

StrategyQA_errors = []
with jsonlines.open("/home/francesco/llm-reasoning-verifier/data/benchmark/models/outputs/o1-mini/judge/output_batch_api_data_StrategyQA_range_0_683_model_o1-mini.jsonl", "r") as reader:
    for row in reader:
        match = re.search(r"\\boxed\{(.*?)\}", row["response"]["body"]["choices"][0]["message"]["content"])
        annotation = match.group(1) if match else ""
        if annotation != "-1" and annotation != '':
            StrategyQA_errors.append(int(annotation))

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
plt.title('Distribution of Error Positions - LLM-as-a-judge', fontsize=22)
plt.tight_layout()
plt.savefig('plots/img/judge_o1-mini_error_steps.pdf', dpi=300)