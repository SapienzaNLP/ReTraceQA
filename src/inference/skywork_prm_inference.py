import os
import re
import torch
import random
import numpy as np
import yaml
from transformers import set_seed
import jsonlines
from transformers import AutoTokenizer
from tqdm import tqdm
from argparse import ArgumentParser
from src.model_utils.prm_model import PRM_MODEL
from src.model_utils.io_utils import prepare_input, derive_step_rewards

THRESHOLD = 0.2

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

def format_query(question: str, choices: str):
    if choices:
        query = f"Question:\n{question}\n\nChoices:\n{choices}"
    else:
        query = f"Question:\n{question}"
    return query

def parse_model_output_for_prm(model_output: str):
    steps = []
    pattern = r"<paragraph_(\d+)>\n(.*?)\n</paragraph_(\d+)>"
    matches = re.finditer(pattern, model_output, re.DOTALL)
    for match in matches:
        steps.append(match.group(2))
    return "\n".join(steps)

def qwen_prm_inference(
        model_name: str,
        config_path: str,
    ):

    config = load_config(config_path=config_path)

    seed = config["seed"]
    input_dir = config["input_dir"]
    output_dir = config["output_dir"]

    set_seeds(seed)

    output_dir = f'{output_dir}/{model_name.split("/")[-1]}/prm'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = PRM_MODEL.from_pretrained(
        model_name, 
        device_map="auto", 
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).eval()

    for input_file in os.listdir(input_dir):
        if input_file.endswith(".jsonl"):
            with jsonlines.open(os.path.join(input_dir, input_file), 'r') as f:
                output_path = os.path.join(output_dir, f'output_{input_file.split(".")[0]}_model_{model_name.split("/")[-1]}.jsonl')
                with jsonlines.open(output_path, 'w') as writer:
                    for line in tqdm(f):
                        query = format_query(line["question"], line["choices"])
                        model_output = parse_model_output_for_prm(line["model_output"])

                        input_ids, steps, reward_flags = prepare_input(problem=query, response=model_output, tokenizer=tokenizer, step_token="\n")
                        input_ids = torch.LongTensor(input_ids).unsqueeze(0)
                        reward_flags = torch.LongTensor(reward_flags).unsqueeze(0)
                        attention_mask = torch.ones_like(input_ids)
                        _, _, rewards = model(input_ids=input_ids, attention_mask=attention_mask, return_probs=True)
                        step_rewards = derive_step_rewards(rewards, reward_flags)

                        prediction = next((i for i, score in enumerate(step_rewards[0]) if score < THRESHOLD), -1)

                        output_dict = {
                            **{key: value for key, value in line.items()}, 
                            "prediction": str(prediction),
                            "step_reward": step_rewards[0],
                        }

                        writer.write(output_dict)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate reward model (decoder)")
    parser.add_argument(
        "--model_name", 
        help="Path to the model or model identifier from huggingface.co/models",
        type=str,
        default="Skywork/Skywork-o1-Open-PRM-Qwen-2.5-7B"
    )
    parser.add_argument("--config_path", help="Path to config of the Skywork PRM model.", type=str)
    args = parser.parse_args()
    qwen_prm_inference(**vars(args))