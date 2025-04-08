import os
import yaml
import torch
import random
import numpy as np
from argparse import ArgumentParser
from transformers import AutoTokenizer, set_seed
import torch
from peft import LoraConfig
from typing import List, Dict
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel, set_seed
from trl import GRPOConfig, GRPOTrainer
from src.data.reward_collator import RewardModelDecoderCollator
from src.data.data_loader import DATASET_TO_LOADER
import statistics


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



def create_reward_function():
    
    model_name = "Qwen/Qwen2.5-Math-PRM-7B"

    reward_model = AutoModel.from_pretrained(model_name, trust_remote_code=True, device_map="cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    def make_step_rewards(logits, token_masks):
        probabilities = F.softmax(logits, dim=-1)
        probabilities = probabilities * token_masks.unsqueeze(-1) # bs, seq_len, num_labels
        
        all_scores_res = []
        for i in range(probabilities.size(0)):
            sample = probabilities[i] # seq_len, num_labels
            positive_probs = sample[sample != 0].view(-1, 2)[:, 1] # valid_tokens, num_labels
            non_zero_elements_list = positive_probs.cpu().tolist()
            all_scores_res.append(non_zero_elements_list)
        return all_scores_res


    def reward_func(
        prompts: List[List[Dict]], 
        completions: List[List[Dict]],
        answer: List[str], 
        **kwargs
    ) -> List[float]:

        rewards = []
        gold_output = answer[0]

        for p, c in zip(prompts, completions):
            data = {
                "system": "Please reason step by step, and put your final answer within \\boxed{}.",
                "query": p[1]["content"],
                "response": [step.strip() for step in c[0]["content"].split("\n")]
            }

            messages = [
                {"role": "system", "content": data['system']},
                {"role": "user", "content": data['query']},
                {"role": "assistant", "content": "<extra_0>".join(data['response']) + "<extra_0>"},
            ]
            conversation_str = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=False
            )

            input_ids = tokenizer.encode(
                conversation_str, 
                return_tensors="pt", 
            ).to(reward_model.device)

            outputs = reward_model(input_ids=input_ids)

            step_sep_id = tokenizer.encode("<extra_0>")[0]
            token_masks = (input_ids == step_sep_id)
            step_reward = make_step_rewards(outputs[0], token_masks)

            rewards.append(torch.prod(torch.Tensor(step_reward[0])))

        return rewards


    return reward_func

def grpo(config_path: str) -> None:
    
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
    data_loader = DATASET_TO_LOADER[dataset_alias](
        dataset_path=dataset_path,
        dataset_name=dataset_name,
        dataset_split=dataset_split,
        seed=seed,
        test_size=test_size,
        system_prompt=system_prompt,
    )

    dataset = data_loader.format_dataset()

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
        device_map="cuda:1"
        # attn_implementation="flash_attention_2",
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"

    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.bos_token
        tokenizer.pad_token_id = tokenizer.bos_token_id

    config["training_arguments"]["run_name"] = f'reward-{dataset_alias}-{model_alias}'
    config["training_arguments"]["output_dir"] = os.path.join(config["training_arguments"]["output_dir"], dataset_alias, model_alias)
    best_model_path = os.path.join(config["training_arguments"]["output_dir"], "checkpoint_best")

    training_args = GRPOConfig(**config["training_arguments"])
    
    peft_config = None
    if config["is_peft"]:
        peft_config = LoraConfig(**config["peft_arguments"])

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        reward_funcs=create_reward_function(),
        args=training_args,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(output_dir=best_model_path)


if __name__ == "__main__":
    parser = ArgumentParser(description="Train a model with GRPO")
    parser.add_argument("--config_path", help="Path to the config", type=str)
    args = parser.parse_args()
    grpo(**vars(args))
