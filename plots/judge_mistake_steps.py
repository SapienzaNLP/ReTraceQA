import matplotlib.pyplot as plt
import numpy as np
import csv
import jsonlines
import re
from collections import defaultdict


"""
TODO: eliminate, not resulting in nothing concrete
This file contains the logic to plot the mistake done by the judge conditioned by the lenght of the reasoning trace 
"""

def compute_number_of_steps(model_output: str):
    steps = []
    pattern = r"<paragraph_(\d+)>\n(.*?)\n</paragraph_(\d+)>"
    matches = re.finditer(pattern, model_output, re.DOTALL)
    for match in matches:
        steps.append(match.group(2))
    return len(steps)

commonsense_qa_errors = {4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}
commonsense_qa_steps = {4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}
with jsonlines.open("/home/francesco/llm-reasoning-verifier/data/benchmark/models/outputs/o1-mini/judge/output_batch_api_data_commonsense_qa_range_0_1136_model_o1-mini.jsonl", "r") as judge_reader, \
    jsonlines.open("data/benchmark/annotated/commonsense_qa.jsonl", "r") as human_reader:
    for judge_row, human_row in zip(judge_reader, human_reader):
        match = re.search(r"\\boxed\{(.*?)\}", judge_row["response"]["body"]["choices"][0]["message"]["content"])
        judge_annotation = match.group(1) if match else ""
        human_annotation = human_row["annotation"]

        if human_annotation == '' or human_row["flag"] == "ERROR":
            continue
        if judge_annotation == '':
            continue
        
        if human_annotation != judge_annotation: # count the number of steps in the model output if the judge makes an error
            commonsense_qa_errors[compute_number_of_steps(human_row["model_output"])] += 1
        commonsense_qa_steps[compute_number_of_steps(human_row["model_output"])] += 1

commonsense_qa_errors_occ = []
for k,v in  commonsense_qa_errors.items():
    commonsense_qa_errors_occ += [k] * v

commonsense_qa_steps_occ = []
for k,v in  commonsense_qa_steps.items():
    commonsense_qa_steps_occ += [1/commonsense_qa_steps[k]] * commonsense_qa_errors[k]

openbookqa_errors = {4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}
openbookqa_steps = {4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}
with jsonlines.open("/home/francesco/llm-reasoning-verifier/data/benchmark/models/outputs/o1-mini/judge/output_batch_api_data_openbookqa_range_0_447_model_o1-mini.jsonl", "r") as judge_reader, \
    jsonlines.open("data/benchmark/annotated/openbookqa.jsonl", "r") as human_reader:
    for judge_row, human_row in zip(judge_reader, human_reader):
        match = re.search(r"\\boxed\{(.*?)\}", judge_row["response"]["body"]["choices"][0]["message"]["content"])
        judge_annotation = match.group(1) if match else ""
        human_annotation = human_row["annotation"]

        if human_annotation == '' or human_row["flag"] == "ERROR":
            continue
        if judge_annotation == '':
            continue
        
        if human_annotation != judge_annotation: # count the number of steps in the model output if the judge makes an error
            openbookqa_errors[compute_number_of_steps(human_row["model_output"])] += 1
        openbookqa_steps[compute_number_of_steps(human_row["model_output"])] += 1

openbookqa_errors_occ = []
for k,v in  openbookqa_errors.items():
    openbookqa_errors_occ += [k] * v

openbookqa_steps_occ = []
for k,v in  openbookqa_steps.items():
    openbookqa_steps_occ += [1/openbookqa_steps[k]] * openbookqa_errors[k]

qasc_errors = {4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}
qasc_steps = {4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}
with jsonlines.open("/home/francesco/llm-reasoning-verifier/data/benchmark/models/outputs/o1-mini/judge/output_batch_api_data_qasc_range_0_509_model_o1-mini.jsonl", "r") as judge_reader, \
    jsonlines.open("data/benchmark/annotated/qasc.jsonl", "r") as human_reader:
    for judge_row, human_row in zip(judge_reader, human_reader):
        match = re.search(r"\\boxed\{(.*?)\}", judge_row["response"]["body"]["choices"][0]["message"]["content"])
        judge_annotation = match.group(1) if match else ""
        human_annotation = human_row["annotation"]

        if human_annotation == '' or human_row["flag"] == "ERROR":
            continue
        if judge_annotation == '':
            continue
        
        if human_annotation != judge_annotation: # count the number of steps in the model output if the judge makes an error
            qasc_errors[compute_number_of_steps(human_row["model_output"])] += 1
        qasc_steps[compute_number_of_steps(human_row["model_output"])] += 1

qasc_errors_occ = []
for k,v in  qasc_errors.items():
    qasc_errors_occ += [k] * v

qasc_steps_occ = []
for k,v in  qasc_steps.items():
    qasc_steps_occ += [1/qasc_steps[k]] * qasc_errors[k]

StrategyQA_errors = {4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}
StrategyQA_steps = {4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}
with jsonlines.open("/home/francesco/llm-reasoning-verifier/data/benchmark/models/outputs/o1-mini/judge/output_batch_api_data_StrategyQA_range_0_683_model_o1-mini.jsonl", "r") as judge_reader, \
    jsonlines.open("data/benchmark/annotated/StrategyQA.jsonl", "r") as human_reader:
    for judge_row, human_row in zip(judge_reader, human_reader):
        match = re.search(r"\\boxed\{(.*?)\}", judge_row["response"]["body"]["choices"][0]["message"]["content"])
        judge_annotation = match.group(1) if match else ""
        human_annotation = human_row["annotation"]

        if human_annotation == '' or human_row["flag"] == "ERROR":
            continue
        if judge_annotation == '':
            continue
        
        if human_annotation != judge_annotation: # count the number of steps in the model output if the judge makes an error
            StrategyQA_errors[compute_number_of_steps(human_row["model_output"])] += 1
        StrategyQA_steps[compute_number_of_steps(human_row["model_output"])] += 1

StrategyQA_errors_occ = []
for k,v in  StrategyQA_errors.items():
    StrategyQA_errors_occ += [k] * v

StrategyQA_steps_occ = []
for k,v in  StrategyQA_steps.items():
    StrategyQA_steps_occ += [1/StrategyQA_steps[k]] * StrategyQA_errors[k]

# Define bins from 0 to 9
bins = np.arange(4, 11) - 0.5

# Plot settings
plt.figure(figsize=(10, 6))
plt.grid(axis='x', linestyle='--', alpha=0.7)

# Define histogram plotting function with a unique style
def plot_hist(data, weights, label, color, linestyle, marker):
    hist, _ = np.histogram(data, bins=bins, weights=weights , density=False)
    centers = (bins[:-1] + bins[1:]) / 2
    plt.plot(centers, hist, label=label, color=color, linestyle=linestyle, marker=marker, linewidth=2, markersize=6)

print(commonsense_qa_errors_occ)

print(commonsense_qa_steps_occ)

# Plot each dataset
plot_hist(commonsense_qa_errors_occ, commonsense_qa_steps_occ, 'CommonsenseQA', '#1f77b4', '-', 'o')
plot_hist(openbookqa_errors_occ, openbookqa_steps_occ, 'OpenBookQA', '#ff7f0e', '--', 's')
plot_hist(qasc_errors_occ,qasc_steps_occ, 'QASC', '#2ca02c', '-.', 'D')
plot_hist(StrategyQA_errors_occ, StrategyQA_steps_occ, 'StrategyQA', '#d62728', ':', '^')

# Final adjustments
plt.xlabel('Steps of the Generated Reasoning', fontsize=20)
plt.ylabel('Frequency', fontsize=20)
plt.xticks(np.arange(4, 10, 1), fontsize=16)
plt.yticks(fontsize=16)
plt.legend(frameon=True, fontsize=14)
plt.title('Distribution of the Judge Mistakes Over Different Output Lenghts', fontsize=22)
plt.tight_layout()
plt.savefig('plots/img/judge_o1-mini_mistakes_steps.pdf', dpi=300)