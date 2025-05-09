import os
import re
import argparse
import jsonlines
from tqdm import tqdm
from collections import defaultdict


def parse_model_output(model_output: str) -> list:
    pattern = re.compile(
        r'\n\n|\n',
        re.MULTILINE
    )
    steps = [step.strip() for step in pattern.split(model_output)]
    return steps

def organize_steps(model_output: list) -> str:
    organized_steps = []
    for i, step in enumerate(model_output):
        step_start_string = f'<paragraph_{i}>'
        step_end_string = f'</paragraph_{i}>'
        organized_steps.append(f'{step_start_string}\n{step}\n{step_end_string}')
    return "\n\n".join(organized_steps)

def parse_input_for_judge(
        input_dir: str,
        generation_index: int,
        output_dir: str
    ):

    output_data = defaultdict(list)
    for filename in os.listdir(input_dir):
        if filename.endswith('.jsonl'):
            file_path = os.path.join(input_dir, filename)
            model_name = filename.split('.jsonl')[0]
            with jsonlines.open(file_path, 'r') as file:
                for line in tqdm(file):
                    if line["generation_index"] == generation_index:
                        line["model_name"] = model_name
                        if line["choices"]:
                            line["choices"] = "\n".join([f'{label}. {text}' for label, text in zip(line["choices"]["label"], line["choices"]["text"])])
                        line["model_output"] = parse_model_output(line["model_output"])
                        line["model_output"] = organize_steps(line["model_output"])
                        output_data[model_name].append(line)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    dataset_alias = input_dir.split("/")[-3]
    for model_name, data in output_data.items():
        output_path = os.path.join(output_dir, f"{dataset_alias}_{model_name}_generation_index={generation_index}.jsonl")
        with jsonlines.open(output_path, "w") as f:
            for element in data:
                f.write(element)
        

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the Benchmark.")
    parser.add_argument("--input_dir", type=str, help="Path to the directory containing JSONL files.")
    parser.add_argument("--generation_index", type=int, default=1, help="Generation index to filter the data.")
    parser.add_argument("--output_dir", type=str, help="Path to the directory containing JSONL files.")
    args = parser.parse_args()
    parse_input_for_judge(args.input_dir, args.generation_index, args.output_dir)