import ast
import yaml
import torch
import random
import numpy as np
import evaluate
from argparse import ArgumentParser
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, set_seed
from datasets import Dataset, load_dataset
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
    return config


def preprocess_function_v3(examples: Dataset, tokenizer: AutoTokenizer):
    concatenated_texts = []
    labels = []
    for question, solution_correctness, steps, first_error_step in zip(
        examples["question"], 
        examples["model_output_solution_correctness"],
        examples["model_output_steps"],
        examples["model_output_solution_first_error_step"]
    ):  
        steps = ast.literal_eval(steps)
        if "correct" in solution_correctness:
            for i in range(len(steps)):
                concatenated_texts.append(question + " [SEP] " + " [SEP] ".join(steps[:i+1]))
                labels.append(1)
        elif "wrong" in solution_correctness:
            first_error_step = int(first_error_step)
            if first_error_step == 1:
                concatenated_texts.append(question + " [SEP] " + steps[0])
                labels.append(0)
            else:
                for i in range(first_error_step):
                    concatenated_texts.append(question + " [SEP] " + " [SEP] ".join(steps[:i+1]))
                    labels.append(0) if i == first_error_step - 1 else labels.append(1)

    # Perform random oversampling of the instances with labels=0
    positive_indices = [i for i, label in enumerate(labels) if label == 1]
    negative_indices = [i for i, label in enumerate(labels) if label == 0]

    # Determine the number of samples to match
    num_positive_samples = len(positive_indices)
    num_negative_samples = len(negative_indices)

    # Oversample negative samples to match the number of positive samples
    if num_negative_samples < num_positive_samples:
        oversampled_negative_indices = random.choices(negative_indices, k=num_positive_samples - num_negative_samples)
        negative_indices.extend(oversampled_negative_indices)

    # Combine the indices and sort them
    selected_indices = sorted(positive_indices + negative_indices)

    # Filter concatenated_texts and labels based on selected indices
    concatenated_texts = [concatenated_texts[i] for i in selected_indices]
    labels = [labels[i] for i in selected_indices]
    # # Downsample the concatenated_texts and labels where label=1
    # positive_indices = [i for i, label in enumerate(labels) if label == 1]
    # negative_indices = [i for i, label in enumerate(labels) if label == 0]

    # # Determine the number of samples to keep
    # num_positive_samples = len(positive_indices)
    # num_negative_samples = len(negative_indices)

    # # Downsample positive samples to match the number of negative samples
    # if num_positive_samples > num_negative_samples:
    #     positive_indices = random.sample(positive_indices, num_negative_samples)

    # # Combine the indices and sort them
    # selected_indices = sorted(positive_indices + negative_indices)

    # # Filter concatenated_texts and labels based on selected indices
    # concatenated_texts = [concatenated_texts[i] for i in selected_indices]
    # labels = [labels[i] for i in selected_indices]
            
    tokenized_dataset = tokenizer(
        concatenated_texts,
        truncation=True,
        padding=True,
        max_length=1024
    )
    tokenized_dataset["labels"] = labels

    return tokenized_dataset


def preprocess_function_v2(examples: Dataset, tokenizer: AutoTokenizer):
    concatenated_texts = []
    labels = []
    for question, solution_correctness, steps, first_error_step in zip(
        examples["question"], 
        examples["model_output_solution_correctness"],
        examples["model_output_steps"],
        examples["model_output_solution_first_error_step"]
    ):  
        steps = ast.literal_eval(steps)
        if "correct" in solution_correctness:
            for i in range(len(steps) - 1):
                concatenated_texts.append(question + " [SEP] " + steps[i] + " [SEP] " + steps[i + 1])
                labels.append(1)
        elif "wrong" in solution_correctness:
            first_error_step = int(first_error_step)
            if first_error_step == 1:
                concatenated_texts.append(question + " [SEP] " + steps[0])
                labels.append(0)
            else:
                for i in range(first_error_step - 1):
                    concatenated_texts.append(question + " [SEP] " + steps[i] + " [SEP] " + steps[i + 1])
                    labels.append(0) if i == first_error_step - 2 else labels.append(1)

    # Downsample the concatenated_texts and labels where label=1
    positive_indices = [i for i, label in enumerate(labels) if label == 1]
    negative_indices = [i for i, label in enumerate(labels) if label == 0]

    # Determine the number of samples to keep
    num_positive_samples = len(positive_indices)
    num_negative_samples = len(negative_indices)

    # Downsample positive samples to match the number of negative samples
    if num_positive_samples > num_negative_samples:
        positive_indices = random.sample(positive_indices, num_negative_samples)

    # Combine the indices and sort them
    selected_indices = sorted(positive_indices + negative_indices)

    # Filter concatenated_texts and labels based on selected indices
    concatenated_texts = [concatenated_texts[i] for i in selected_indices]
    labels = [labels[i] for i in selected_indices]
            
    tokenized_dataset = tokenizer(
        concatenated_texts,
        truncation=True,
        padding=True,
        max_length=1024
    )
    tokenized_dataset["labels"] = labels

    return tokenized_dataset
    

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


# def compute_loss(outputs, labels, num_items_in_batch):
#     logits = outputs.logits
#     loss_fn = BCEWithLogitsLoss()  # Example loss function
#     loss = loss_fn(logits.view(-1), labels.float().view(-1))
#     return loss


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

    encoded_train = Dataset.from_dict(preprocess_function_v3(train_dataset, tokenizer))
    encoded_eval = Dataset.from_dict(preprocess_function_v3(eval_dataset, tokenizer))
    # encoded_train = train_dataset.map(
    #     lambda examples: preprocess_function_v2(examples, tokenizer), 
    #     batched=True
    # )
    # encoded_eval = eval_dataset.map(
    #     lambda examples: preprocess_function_v2(examples, tokenizer), 
    #     batched=True
    # )

    training_args = TrainingArguments(**config["training_arguments"])

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded_train,
        eval_dataset=encoded_eval,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # eval_results = trainer.evaluate()
    # logger.info(f'Evaluation Results: {eval_results}')

if __name__ == "__main__":
    parser = ArgumentParser(description="Train a reward model to classify a reasoning between correct/incorrect.")
    parser.add_argument("--config_path", help="Path to the model", type=str)
    args = parser.parse_args()
    train_reward_model(**vars(args))