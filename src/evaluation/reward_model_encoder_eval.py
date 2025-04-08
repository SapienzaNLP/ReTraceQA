import os
import csv
import yaml
import json
import torch
import random
import torch
import evaluate
import numpy as np
from argparse import ArgumentParser
from transformers import AutoTokenizer, set_seed
from loguru import logger
from tqdm import tqdm
import statistics as stats
from transformers import AutoModelForSequenceClassification, AutoTokenizer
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


def tokenize_fn(examples, tokenizer):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding=False  # the DataCollatorWithPadding will pad later
    )


def accuracy(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy_metric = evaluate.load("accuracy")
    return accuracy_metric.compute(predictions=predictions, references=labels)



def reward_model_encoder_eval(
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
    output_dir = config["output_dir"]

    set_seeds(seed)

    dataset_alias = dataset_path.split("/")[-1]
    data_loader = DATASET_TO_LOADER[dataset_alias+"-enc"](
        dataset_path=dataset_path,
        dataset_name=dataset_name,
        dataset_split=dataset_split,
        seed=seed,
        test_size=test_size,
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
    
    if "ModernBERT" in ckpt_path:
        tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            ckpt_path, 
            reference_compile=False, ## Special arg for ModernBERT models
            num_labels=2
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            ckpt_path, 
            num_labels=2
        )
    
    if config["is_peft"]:
        model.load_adapter(ckpt_path)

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
    
    tokenized_eval = dataset.map(
        lambda batch: tokenize_fn(batch, tokenizer), 
        batched=True
    )

    with open(output_path_tsv, "w") as f_tsv, open(output_path_json, "w") as f_json:
        writer = csv.writer(f_tsv, delimiter="\t")
        writer.writerow(["input_sample", "gold_answer", "accuracy"])
        accuracies = []
        for i, line in tqdm(enumerate(tokenized_eval), total=len(tokenized_eval)):
            logits = model(**line)
            label = line["label"]
            acc = accuracy((logits, label))

            writer.writerow([line["messages"][1]["content"], line["messages"][-1]["content"], acc])
        avg_acc = stats.mean(accuracies)
        json.dump({"average_accuracy": avg_acc}, fp=f_json)
        logger.info(avg_acc)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate reward model (encoder)")
    parser.add_argument("--ckpt_path", help="Path to the model checkpoint", type=str)
    parser.add_argument("--config_path", help="Path to the config")
    args = parser.parse_args()
    reward_model_encoder_eval(**vars(args))
