import os
import json
import jsonlines
from tqdm import tqdm
from argparse import ArgumentParser
from collections import defaultdict


def majority_voting(
    input_dir: str,
    output_dir: str,
) -> None:


    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_file = os.path.join(output_dir, "majority_voting.json")

    output_data = {}
    for file in tqdm(os.listdir(input_dir)):
        if file.endswith(".jsonl"):
            majority_voting = defaultdict(dict)
            model_name = file.split(".jsonl")[0]
            with jsonlines.open(os.path.join(input_dir, file), "r") as in_f:
                for line in in_f:
                    dataset_index = line["dataset_index"]
                    generation_index = line["generation_index"]
                    answer = line["answer"]
                    xfinder_extracted_answer = line["xfinder_extracted_answer"]
                    majority_voting[dataset_index]["answer"] = answer
                    if generation_index >= 1 and generation_index <= 10:
                        if "xfinder_extracted_answers" not in majority_voting[dataset_index]:
                            majority_voting[dataset_index]["xfinder_extracted_answers"] = []
                        majority_voting[dataset_index]["xfinder_extracted_answers"].append(xfinder_extracted_answer)

            accuracy = 0
            for dataset_index, data in majority_voting.items():
                majority_label = max(set(data["xfinder_extracted_answers"]), key=data["xfinder_extracted_answers"].count)
                answer = data["answer"]
                if majority_label == answer:
                    accuracy += 1
            accuracy = accuracy / len(majority_voting)

            output_data[model_name] = accuracy

                
    with open(output_file, "w") as out_f:
        json.dump(output_data, out_f, indent=4)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate reward model (decoder)")
    parser.add_argument("--input_dir", help="Path to the data to be evaluated with xFinder", type=str)
    parser.add_argument("--output_dir", help="Path for the output", type=str)
    args = parser.parse_args()
    majority_voting(**vars(args))