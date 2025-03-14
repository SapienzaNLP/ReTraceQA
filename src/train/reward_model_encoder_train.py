import yaml
import torch
import random
import numpy as np
import evaluate
from argparse import ArgumentParser
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, set_seed
from src.data.reward_data_loader import DATASET_TO_LOADER
from src.data.reward_collator import RewardModelEncoderCollator

import os
os.environ["TOKENIZERS_PARALLELISM"] = "true"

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


def train_reward_model(config_path: str):

    config = load_config(config_path=config_path)

    seed = config["seed"]
    dataset_path = config["dataset"]["path"]
    dataset_name = config["dataset"]["name"]
    dataset_split = config["dataset"]["split"]
    strategy = config["dataset"]["strategy"]
    sampling = config["dataset"]["sampling"]
    test_size = config["dataset"]["test_size"]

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
    )

    model_name = config["model_name"]

    if "ModernBERT" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            reference_compile=False, ## Special arg for ModernBERT models
            num_labels=2
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=2
        )

    tokenized_train = dataset["train"].map(
        lambda batch: tokenize_fn(batch, tokenizer), 
        batched=True
    )
    tokenized_eval = dataset["test"].map(
        lambda batch: tokenize_fn(batch, tokenizer), 
        batched=True
    )

    training_args = TrainingArguments(**config["training_arguments"])

    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=RewardModelEncoderCollator(tokenizer=tokenizer),
        compute_metrics=accuracy,
    )

    trainer.train()

if __name__ == "__main__":
    parser = ArgumentParser(description="Train a reward model to classify a reasoning between correct/incorrect.")
    parser.add_argument("--config_path", help="Path to the model", type=str)
    args = parser.parse_args()
    train_reward_model(**vars(args))