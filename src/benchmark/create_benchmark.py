import os
import re
import csv
import argparse
import jsonlines
from collections import defaultdict
import random

def parse_model_output(model_output: str) -> str:
    # model_output = [
    #     m.strip()
    #     for m in re.split(
    #         # r'\n\n|\n',
    #         r'^###Step \d\. |^###Step \d\: |\n\n###Step \d\. |\n\n###Step \d\: |\n###Step \d\. |\n###Step \d\: '
    #         r'|^Step \d\. |^Step \d\: |\n\nStep \d\. |\n\nStep \d\: |\nStep \d\. |\nStep \d\: '
    #         r'|\n\n\d\. |\n\n\d\: |\n\d\. |\n\d\: |\n\* |\n\*\. '
    #         r'|\n\*\: '
    #         r'|\n\n',
    #         r'|\n- |',
    #         # r'| - |'
    #         model_output
    #     )
    #     if m and len(m.strip()) > 5
    # ]

    # pattern = re.compile(
    #     r'\n\s*\n|(?=^(?:Step\s+\d+[:.]|\d+[.)]\s|(?:-\s*)?(?:Option\s+)?[A-Z][\.\)]\s))',
    #     re.MULTILINE
    # )

    pattern = re.compile(
        r'\n\n|\n',
        re.MULTILINE
    )

    steps = [step.strip() for step in pattern.split(model_output) if step.strip()]
    return steps

def organize_steps(model_output: list) -> str:
    organized_steps = []
    for i, step in enumerate(model_output):
        step_start_string = f'<step_{i}>'
        step_end_string = f'</step_{i}>'
        organized_steps.append(f'{step_start_string}\n{step}\n{step_end_string}')
    return "\n\n".join(organized_steps)

def create_benchmark(input_dir, output_dir):
    data = defaultdict(list)
    for filename in os.listdir(input_dir):
        if filename.endswith('.jsonl'):
            file_path = os.path.join(input_dir, filename)
            model_name = filename.split('.jsonl')[0]
            with jsonlines.open(file_path, 'r') as file:
                for line in file:
                    if line["generation_index"] == 0:
                        line["model_name"] = model_name
                        line["model_output"] = parse_model_output(line["model_output"])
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
        for element in output_data:
            if element["choices"]:
                element["choices"] = "\n".join([f'{label}. {text}' for label, text in zip(element["choices"]["label"], element["choices"]["text"])])
            element["model_output"] = organize_steps(element["model_output"])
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