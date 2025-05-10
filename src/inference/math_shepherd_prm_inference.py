import os
import re
import torch
import random
import numpy as np
import yaml
from transformers import set_seed
import jsonlines
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.nn.functional as F
from tqdm import tqdm
from argparse import ArgumentParser

THRESHOLD = 0.5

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
    return " ки ".join(steps) + " ки"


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

    good_token = '+'
    bad_token = '-'
    step_tag = 'ки'

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    candidate_tokens = tokenizer.encode(f"{good_token} {bad_token}")[1:] # [648, 387]
    step_tag_id = tokenizer.encode(f"{step_tag}")[-1] # 12902
    model =  AutoModelForCausalLM.from_pretrained(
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

                        input_for_prm = f"{query} {model_output}"
                        input_id = torch.tensor([tokenizer.encode(input_for_prm)])

                        logits = model(input_id).logits[:,:,candidate_tokens]
                        scores = logits.softmax(dim=-1)[:,:,0] 
                        step_scores = scores[input_id == step_tag_id].tolist()

                        prediction = next((i for i, score in enumerate(step_scores) if score < THRESHOLD), -1)

                        output_dict = {
                            **{key: value for key, value in line.items()}, 
                            "prediction": str(prediction),
                            "step_reward": step_scores,
                        }

                        writer.write(output_dict)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate reward model (decoder)")
    parser.add_argument(
        "--model_name", 
        help="Path to the model or model identifier from huggingface.co/models",
        type=str,
        default="peiyi9979/math-shepherd-mistral-7b-prm"
    )
    parser.add_argument("--config_path", help="Path to config of the Math Shepherd PRM model.", type=str)
    args = parser.parse_args()
    qwen_prm_inference(**vars(args))