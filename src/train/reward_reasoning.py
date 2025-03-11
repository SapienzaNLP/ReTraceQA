import ast
import yaml
import torch
import random
import numpy as np
import evaluate
from argparse import ArgumentParser
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, set_seed
from datasets import load_dataset
from loguru import logger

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
        config["training_arguments"]["learning_rate"] = float(config["training_arguments"]["learning_rate"])
    return config


def preprocess_function(examples: list, tokenizer: AutoTokenizer):
    concatenated_texts = [
        q + " [SEP] " + " ".join(ast.literal_eval(steps))
        for q, steps in zip(examples["question"], examples["model_output_steps"])
    ]

    labels = [
        1 if correctness.lower() == "correct" else 0
        for correctness in examples["model_output_solution_correctness"]
    ]

    tokenized_dataset = tokenizer(
        concatenated_texts,
        truncation=True,
        padding=True,
        max_length=1024
    )
    tokenized_dataset["labels"] = labels

    return tokenized_dataset


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy_metric = evaluate.load("accuracy")
    return accuracy_metric.compute(predictions=predictions, references=labels)


def train_reward_model(config_path: str):

    config = load_config(config_path=config_path)
    seed = config["seed"]
    set_seeds(seed)

    dataset_path = config["dataset"]["path"]
    dataset_name = config["dataset"]["name"]
    dataset_split = config["dataset"]["split"]
    test_size = config["dataset"]["test_size"]

    dataset = load_dataset(
        path=dataset_path, 
        name=dataset_name, 
        split=dataset_split
    ).train_test_split(test_size=test_size, seed=seed)

    train_dataset = dataset["train"]
    eval_dataset = dataset["test"]

    model_name = config["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, reference_compile=False, num_labels=2)

    encoded_train = train_dataset.map(
        lambda examples: preprocess_function(examples, tokenizer), 
        batched=True
    )
    encoded_eval = eval_dataset.map(
        lambda examples: preprocess_function(examples, tokenizer), 
        batched=True
    )

    training_args = TrainingArguments(**config["training_arguments"])

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded_train,
        eval_dataset=encoded_eval,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    eval_results = trainer.evaluate()
    logger.info(f'Evaluation Results: {eval_results}')

if __name__ == "__main__":
    parser = ArgumentParser(description="Train a reward model to classify a reasoning between correct/incorrect.")
    parser.add_argument("--config_path", help="Path to the model", type=str)
    args = parser.parse_args()
    train_reward_model(**vars(args))