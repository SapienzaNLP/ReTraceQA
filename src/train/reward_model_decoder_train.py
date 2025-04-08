import os
import yaml
import torch
import random
import numpy as np
from argparse import ArgumentParser
from transformers import AutoTokenizer, set_seed
import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
from src.data.reward_collator import RewardModelDecoderCollator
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


def train_reward_model(config_path: str):
    config = load_config(config_path=config_path)

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["WANDB_PROJECT"] = config["wandb_project"]
    os.environ["WANDB_ENTITY"] = config["wandb_entity"]

    seed = config["seed"]
    dataset_path = config["dataset"]["path"]
    dataset_name = config["dataset"]["name"]
    dataset_split = config["dataset"]["split"]
    strategy = config["dataset"]["strategy"]
    sampling = config["dataset"]["sampling"]
    test_size = config["dataset"]["test_size"]
    system_prompt = config["system_prompt"]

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
    )

    test_dataset = dataset["test"]
    ## Create train-eval split for model selection
    train_eval_dataset = dataset["train"].train_test_split(seed=seed, test_size=0.1)
    train_dataset = train_eval_dataset["train"]
    eval_dataset = train_eval_dataset["test"]

    model_name = config["model_name"]
    model_alias = model_name.split("/")[-1]
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2"
    )
    
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    tokenizer.padding_side = "left"

    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.bos_token
        tokenizer.pad_token_id = tokenizer.bos_token_id

    config["training_arguments"]["run_name"] = f'reward-{dataset_alias}-{model_alias}'
    config["training_arguments"]["output_dir"] = os.path.join(config["training_arguments"]["output_dir"], dataset_alias, model_alias)
    best_model_path = os.path.join(config["training_arguments"]["output_dir"], "checkpoint_best")

    training_args = SFTConfig(**config["training_arguments"])
    
    peft_config = None
    if config["is_peft"]:
        peft_config = LoraConfig(**config["peft_arguments"])

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        data_collator=RewardModelDecoderCollator(tokenizer=tokenizer),
        peft_config=peft_config,
    )
    
    trainer.train()
    trainer.save_model(output_dir=best_model_path)
    

if __name__ == "__main__":
    parser = ArgumentParser(description="Train a reward model to classify a reasoning between correct/incorrect.")
    parser.add_argument("--config_path", help="Path to the model", type=str)
    args = parser.parse_args()
    train_reward_model(**vars(args))