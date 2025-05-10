import os
import re
import json
import jsonlines
from tqdm import tqdm
from argparse import ArgumentParser
from collections import defaultdict


def llm_as_a_judge_eval(
    test_input_dir: str,
    judge_input_dir: str,
    output_dir: str,
) -> None:


    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_data = {}
    for test_file in tqdm(os.listdir(test_input_dir)):
        accuracy = {"xfinder": 0, "judge": 0}
        for judge_file in os.listdir(judge_input_dir):
            if test_file.split(".jsonl")[0] in judge_file:
                with jsonlines.open(os.path.join(test_input_dir, test_file), "r") as test_f, \
                    jsonlines.open(os.path.join(judge_input_dir, judge_file), "r") as judge_f:
                        test_lines = list(test_f)
                        judge_lines = list(judge_f)
                        for test_line, judge_line in zip(test_lines, judge_lines):
                            xfinder_accuracy = test_line["xfinder_accuracy"]
                            judge_prediction = ""
                            if "o1-mini" in judge_file or "4o" in judge_file:
                                match = re.search(r"\\boxed\{(.*?)\}", judge_line["response"]["body"]["choices"][0]["message"]["content"])
                                judge_prediction = match.group(1) if match else ""
                            if judge_prediction == "-1" and xfinder_accuracy == 1:
                                accuracy["xfinder"] += 1
                                accuracy["judge"] += 1
                            elif judge_prediction == "-1" and xfinder_accuracy != 1:
                                accuracy["judge"] += 1
                            elif judge_prediction != "-1" and xfinder_accuracy == 1:
                                accuracy["xfinder"] += 1
                            

                        accuracy["xfinder"] = accuracy["xfinder"] / len(test_lines)
                        accuracy["judge"] = accuracy["judge"] / len(judge_lines)
                        output_data[test_file] = accuracy

    dataset_name = test_input_dir.split("/")[-1]
    total_xfinder = 0
    total_judge = 0
    for _, v in output_data.items():
        total_xfinder += v["xfinder"]
        total_judge += v["judge"]
    output_data["average"] = {
        "xfinder": total_xfinder / len(output_data),
        "judge": total_judge / len(output_data),
    }
    output_file = os.path.join(output_dir, f"{dataset_name}_accuracy.json")               
    with open(output_file, "w") as out_f:
        json.dump(output_data, out_f, indent=4)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate SLMs with LLM-as-a-judge")
    parser.add_argument("--test_input_dir", help="Path to the SLM data to be evaluated with", type=str)
    parser.add_argument("--judge_input_dir", help="Path to the output of the Judge", type=str)
    parser.add_argument("--output_dir", help="Path for the output", type=str)
    args = parser.parse_args()
    llm_as_a_judge_eval(**vars(args))