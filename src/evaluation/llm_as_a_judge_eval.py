import os
import re
import json
import jsonlines
from tqdm import tqdm
from argparse import ArgumentParser


def llm_as_a_judge_eval(
    test_input_dir: str,
    judge_input_dir: str,
    judge_answer_extractor_dir: str,
    output_dir: str,
) -> None:


    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_data = {}
    for test_file in tqdm(os.listdir(test_input_dir)):
        accuracy = {"xfinder": 0, "judge": 0, "judge_answer_extractor": 0}
        for judge_file, judge_answer_extractor_file in zip(os.listdir(judge_input_dir), os.listdir(judge_answer_extractor_dir)):
            if test_file.split(".jsonl")[0] in judge_file and judge_file.split(".jsonl")[0] in judge_answer_extractor_file:
                with jsonlines.open(os.path.join(test_input_dir, test_file), "r") as test_f, \
                    jsonlines.open(os.path.join(judge_input_dir, judge_file), "r") as judge_f, \
                    jsonlines.open(os.path.join(judge_answer_extractor_dir, judge_answer_extractor_file), "r") as judge_answer_extractor_f:
                        test_lines = list(test_f)
                        judge_lines = list(judge_f)
                        judge_answer_extractor_lines = list(judge_answer_extractor_f)
                        for test_line, judge_line, judge_answer_extractor_line in zip(test_lines, judge_lines, judge_answer_extractor_lines):
                            xfinder_accuracy = test_line["xfinder_accuracy"]
                            judge_prediction = ""
                            judge_answer_extractor_prediction = ""
                            if "o1-mini" in judge_file or "4o" in judge_file:
                                judge_match = re.search(r"\\boxed\{(.*?)\}", judge_line["response"]["body"]["choices"][0]["message"]["content"])
                                judge_prediction = judge_match.group(1) if judge_match else ""
                            if "o1-mini" in judge_answer_extractor_file or "4o" in judge_answer_extractor_file:
                                judge_answer_extractor_match = re.search(r"\\boxed\{(.*?)\}", judge_answer_extractor_line["response"]["body"]["choices"][0]["message"]["content"])
                                judge_answer_extractor_prediction = judge_answer_extractor_match.group(1) if judge_answer_extractor_match else ""
                            if judge_prediction == "-1":
                                accuracy["judge"] += 1
                            if xfinder_accuracy == 1:
                                accuracy["xfinder"] += 1
                            if judge_answer_extractor_prediction == "1":
                                accuracy["judge_answer_extractor"] += 1
                            

                        accuracy["xfinder"] = accuracy["xfinder"] / len(test_lines)
                        accuracy["judge"] = accuracy["judge"] / len(judge_lines)
                        accuracy["judge_answer_extractor"] = accuracy["judge_answer_extractor"] / len(judge_answer_extractor_lines)
                        output_data[test_file] = accuracy

    dataset_name = test_input_dir.split("/")[-1]
    total_xfinder = 0
    total_judge = 0
    total_judge_answer_extractor = 0
    for _, v in output_data.items():
        total_xfinder += v["xfinder"]
        total_judge += v["judge"]
        total_judge_answer_extractor += v["judge_answer_extractor"]
    output_data["average"] = {
        "xfinder": total_xfinder / len(output_data),
        "judge": total_judge / len(output_data),
        "judge_answer_extractor": total_judge_answer_extractor / len(output_data),
    }
    output_file = os.path.join(output_dir, f"{dataset_name}_accuracy.json")               
    with open(output_file, "w") as out_f:
        json.dump(output_data, out_f, indent=4)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate SLMs with LLM-as-a-judge")
    parser.add_argument("--test_input_dir", help="Path to the SLM data to be evaluated", type=str)
    parser.add_argument("--judge_input_dir", help="Path to the output of the Judge", type=str)
    parser.add_argument("--judge_answer_extractor_dir", help="Path to the output of the Judge Answer Extractor", type=str)
    parser.add_argument("--output_dir", help="Path for the output", type=str)
    args = parser.parse_args()
    llm_as_a_judge_eval(**vars(args))