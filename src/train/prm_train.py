import os
import torch
import random
import numpy as np
from src.models.configuration_qwen2_rm import Qwen2RMConfig
from src.models.modeling_qwen2_rm import Qwen2ForProcessRewardModel
import torch.nn.functional as F
from transformers import AutoTokenizer, Trainer, TrainingArguments
from argparse import ArgumentParser
import yaml
from datasets import load_dataset
from transformers import DataCollatorForTokenClassification
from src.data.prm_data_loader import DATASET_TO_LOADER

import torch
from transformers import set_seed
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

STEP_SPECIAL_TOKEN = "<extra_0>"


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


def construct_tokenize_and_align_labels(tokenizer: AutoTokenizer, system_prompt:str):
    def tokenize_and_align_labels(examples):
        conversations = []

        for problem, steps in zip(examples["problem"], examples['steps']):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": problem},
                {"role": "assistant", "content": STEP_SPECIAL_TOKEN.join(steps) + STEP_SPECIAL_TOKEN},
            ]
            conversation_str = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=False
            )
            conversations.append(conversation_str)

        tokenized_inputs = tokenizer(conversations, padding=True)
        step_sep_id = tokenizer.encode(STEP_SPECIAL_TOKEN)[0]

        labels = []
        for batch_idx, input_ids in enumerate(tokenized_inputs["input_ids"]):
            label_ids = []
            token_masks = torch.Tensor(input_ids) == step_sep_id

            step_count = 0
            for i, mask in enumerate(token_masks):
                if not mask:
                    label_ids.append(-100)
                else:
                    if step_count == examples["label"][batch_idx]:
                        label_ids.append(0)
                    else:
                        label_ids.append(1)
                    step_count += 1

            labels.append(label_ids)  
            
        tokenized_inputs["labels"] = labels

        return tokenized_inputs

    return tokenize_and_align_labels


def main(
    config_path: str
):
    
    config = load_config(config_path=config_path)

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["WANDB_PROJECT"] = config["wandb_project"]
    os.environ["WANDB_ENTITY"] = config["wandb_entity"]

    seed = config["seed"]
    dataset_path = config["dataset"]["path"]
    dataset_name = config["dataset"]["name"]
    dataset_split = config["dataset"]["split"]
    test_size = config["dataset"]["test_size"]
    system_prompt = config["system_prompt"]

    set_seeds(seed)

    dataset_alias = dataset_path.split("/")[-1]

    dataset = load_dataset(dataset_path, dataset_name)[dataset_split]
    dataset = dataset.train_test_split(test_size)

    model_name = config["model_name"]
    model_alias = model_name.split("/")[-1]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    tokenizer.add_tokens([STEP_SPECIAL_TOKEN], special_tokens=True)

    train_dataset = dataset["train"].map(construct_tokenize_and_align_labels(tokenizer, system_prompt), batched=True, remove_columns=dataset["train"].column_names)
    eval_dataset = dataset["test"].map(construct_tokenize_and_align_labels(tokenizer, system_prompt), batched=True, remove_columns=dataset["test"].column_names)
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer, padding=True, max_length=2048) # TODO: Understand better the usage of truncation|padding|max_len

    model = Qwen2ForProcessRewardModel.from_pretrained(
        model_name, 
        # device_map="auto", 
        torch_dtype=torch.bfloat16
    )

    # model.resize_token_embeddings(len(tokenizer))

    peft_config = None
    if config["is_peft"]:
        peft_config = LoraConfig(**config["peft_arguments"])
        # model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, peft_config)

    config["training_arguments"]["run_name"] = f'reward-{dataset_alias}-{model_alias}'
    config["training_arguments"]["output_dir"] = os.path.join(config["training_arguments"]["output_dir"], dataset_alias, model_alias)
    best_model_path = os.path.join(config["training_arguments"]["output_dir"], "checkpoint_best")

    training_args = TrainingArguments(**config["training_arguments"])

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(output_dir=best_model_path)


if __name__ == "__main__":
    parser = ArgumentParser(description="Train reward model (decoder)")
    parser.add_argument("--config_path", help="Path to the config")
    args = parser.parse_args()
    main(**vars(args))