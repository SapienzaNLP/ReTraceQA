import os
import csv
import yaml
import json
import torch
import random
import torch
import numpy as np
from argparse import ArgumentParser
from transformers import AutoTokenizer, set_seed
from loguru import logger
from tqdm import tqdm
import statistics as stats
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.data.reward_data_loader import DATASET_TO_LOADER

def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def accuracy(ground_truth: str, generated_text: str, index: int):
    try:
        label = ground_truth.split("Correctness: ")[1].strip()
        model_prediction = generated_text.split("Correctness: ")[1].split("\n")[0].strip()
    except:
        logger.warning(f'Pattern "Correctness: " not found at index {index}')
        return 0
    return 1 if label == model_prediction else 0


def reward_model_decoder_eval(
    ckpt_path: str,
    config_path: str
) -> None:

    config = load_config(config_path=config_path)

    seed = config["seed"]
    dataset_path = config["dataset"]["path"]
    dataset_name = config["dataset"]["name"]
    dataset_split = config["dataset"]["split"]
    strategy = config["dataset"]["strategy"]
    sampling = config["dataset"]["sampling"]
    test_size = config["dataset"]["test_size"]
    system_prompt = config["system_prompt"]
    output_dir = config["output_dir"]

    set_seeds(seed)

    dataset_alias = dataset_path.split("/")[-1]
    data_loader = DATASET_TO_LOADER[dataset_alias+"-dec"](
        dataset_path=dataset_path,
        dataset_name=dataset_name,
        dataset_split=dataset_split,
        seed=seed,
        test_size=test_size,
        system_prompt=system_prompt,
    )

    dataset = data_loader.format_dataset(
        strategy=strategy,
        sampling=sampling
    )["test"]

    if sampling is not None:
        if "oversampling" in sampling:
            unique_dataset = []
            seen = set()
            for data in dataset:
                data_tuple = tuple(frozenset(item.items()) for item in data["messages"])
                if data_tuple not in seen:
                    seen.add(data_tuple)
                    unique_dataset.append(data)
            dataset = unique_dataset
    
    model = AutoModelForCausalLM.from_pretrained(
        ckpt_path, 
        torch_dtype=torch.bfloat16, 
        device_map="auto",
        attn_implementation="flash_attention_2"
    )
    if config["is_peft"]:
        model.load_adapter(ckpt_path)

    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
    tokenizer.padding_side = "left"

    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.bos_token
        tokenizer.pad_token_id = tokenizer.bos_token_id

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_path_tsv = None
    output_path_json = None
    if "checkpoint" in ckpt_path:
        ## Fine tuned model: model_name + ckpt
        output_path_tsv = f"{output_dir}/{dataset_alias}/{ckpt_path.split("/")[-2]}_{ckpt_path.split("/")[-1]}.tsv"
        output_path_json = f"{output_dir}/{dataset_alias}/{ckpt_path.split("/")[-2]}_{ckpt_path.split("/")[-1]}.json"
    else:
        ## Zero-shot model: model_name without ckpt
        output_path_tsv = f"{output_dir}/{dataset_alias}/{ckpt_path.split("/")[-1]}.tsv"
        output_path_json = f"{output_dir}/{dataset_alias}/{ckpt_path.split("/")[-1]}.json"


    with open(output_path_tsv, "w") as f_tsv, open(output_path_json, "w") as f_json:
        writer = csv.writer(f_tsv, delimiter="\t")
        writer.writerow(["input_sample", "gold_answer", "model_output", "accuracy"])
        accuracies = []
        for i, line in tqdm(enumerate(dataset), total=len(dataset)):
            inputs = tokenizer.apply_chat_template(
                line["messages"][:-1],
                return_tensors="pt",
                tokenize=True,
                add_generation_prompt=True,
            ).to(model.device)

            model_outputs = model.generate(
                input_ids=inputs,
                max_new_tokens=1024,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )

            generated_text = tokenizer.decode(
                model_outputs.sequences[0][inputs[0].shape[0] :],
                skip_special_tokens=True,
            )

            ground_truth = line["messages"][-1]["content"]

            acc = accuracy(
                ground_truth=ground_truth, 
                generated_text=generated_text,
                index=i
            )

            accuracies.append(acc)

            writer.writerow([line["messages"][1]["content"], line["messages"][-1]["content"], generated_text, acc])
        avg_acc = stats.mean(accuracies)
        json.dump({"average_accuracy": avg_acc}, fp=f_json)
        logger.info(avg_acc)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate reward model (decoder)")
    parser.add_argument("--ckpt_path", help="Path to the model checkpoint", type=str)
    parser.add_argument("--config_path", help="Path to the config")
    args = parser.parse_args()
    reward_model_decoder_eval(**vars(args))
