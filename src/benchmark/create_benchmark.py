import os
import re
import csv
import argparse
import jsonlines
from tqdm import tqdm
from collections import defaultdict
import random

MAX_STEPS = 10
MIN_STEPS = 4
PATTERNS = [
    r'nswer:\n',
]

def parse_model_output(model_output: str) -> list:
    pattern = re.compile(
        r'\n\n|\n',
        re.MULTILINE
    )
    # steps = [step.strip() for step in pattern.split(model_output) if len(step.strip()) > 5]
    steps = [step.strip() for step in pattern.split(model_output)]
    if len(steps[-1]) < 10 and len(steps) > 1:
        steps[-2] = f"{steps[-2]} {steps[-1]}"
        steps.pop(-1)
    return steps

def organize_steps(model_output: list) -> str:
    organized_steps = []
    for i, step in enumerate(model_output):
        step_start_string = f'<paragraph_{i}>'
        step_end_string = f'</paragraph_{i}>'
        organized_steps.append(f'{step_start_string}\n{step}\n{step_end_string}')
    return "\n\n".join(organized_steps)

def create_benchmark(input_dir, output_dir):
    data = defaultdict(list)
    for filename in os.listdir(input_dir):
        if filename.endswith('.jsonl'):
            file_path = os.path.join(input_dir, filename)
            model_name = filename.split('.jsonl')[0]
            with jsonlines.open(file_path, 'r') as file:
                for line in tqdm(file):
                    if line["generation_index"] == 0:
                        line["model_name"] = model_name
                        if line["choices"]:
                            line["choices"] = "\n".join([f'{label}. {text}' for label, text in zip(line["choices"]["label"], line["choices"]["text"])])
                        if any(re.search(pattern, line["model_output"]) for pattern in PATTERNS):
                            continue
                        line["model_output"] = parse_model_output(line["model_output"])
                        if len(line["model_output"]) > MAX_STEPS or len(line["model_output"]) < MIN_STEPS:
                            continue
                        line["model_output"] = organize_steps(line["model_output"])
                        data[model_name].append(line)

    # balancing label per model
    balanced_data = []
    for model, elements in data.items():
        random.shuffle(elements)

        # Group elements by the feature value
        feature_groups = defaultdict(list)
        for element in elements:
            feature_value = element["xfinder_accuracy"]
            feature_groups[feature_value].append(element)

        # Determine the minimum count to balance the groups
        min_count = min(len(feature_groups[1]), len(feature_groups[0]))

        # Randomly sample from each group to ensure 50/50 balance
        balanced_data.extend(
            feature_groups[1][:min_count] + feature_groups[0][:min_count]
        )

    #shuffle per model
    random.shuffle(balanced_data)

    output_data = []
    seen_ids = set()

    for element in balanced_data:
        if element['dataset_index'] in seen_ids:
            continue
        output_data.append(element)
        seen_ids.add(element['dataset_index'])

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    dataset_alias = input_dir.split("/")[-2]
    with jsonlines.open(os.path.join(output_dir, dataset_alias+".jsonl"), "w") as f:
        for element in output_data:
            f.write(element)
    
    with open(os.path.join(output_dir, dataset_alias+".tsv"), "w") as f:
        writer = csv.writer(f, delimiter="\t")
        header = [
            "dataset_index",
            "generation_index",
            "question",
            "choices",
            "facts",
            "answer",
            "model_output",
            "xfinder_extracted_answer",
            "xfinder_accuracy",
            "model_name",
        ]
        writer.writerow(header)
        for element in tqdm(output_data):
            writer.writerow(
                [
                    element["dataset_index"],
                    element["generation_index"],
                    element["question"],
                    element["choices"],
                    element["facts"],
                    element["answer"],
                    element["model_output"],
                    element["xfinder_extracted_answer"],
                    element["xfinder_accuracy"],
                    element["model_name"],
                ]
            )
        

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the Benchmark.")
    parser.add_argument("--input_dir", type=str, help="Path to the directory containing JSONL files.")
    parser.add_argument("--output_dir", type=str, help="Path to the directory containing JSONL files.")
    args = parser.parse_args()
    content = create_benchmark(args.input_dir, args.output_dir)