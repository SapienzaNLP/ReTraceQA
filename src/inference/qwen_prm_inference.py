import os
import re
import torch
import random
import numpy as np
import yaml
from transformers import set_seed
import jsonlines
from transformers import AutoModel, AutoTokenizer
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
    return "<extra_0>".join(steps) + "<extra_0>"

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


def qwen_prm_inference(
        model_name: str,
        config_path: str,
    ):

    config = load_config(config_path=config_path)

    seed = config["seed"]
    input_dir = config["input_dir"]
    mcqa_system_prompt = config["mcqa_system_prompt"]
    bool_system_prompt = config["bool_system_prompt"]
    output_dir = config["output_dir"]

    set_seeds(seed)

    output_dir = f'{output_dir}/{model_name.split("/")[-1]}/prm'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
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
                        system_prompt = bool_system_prompt if not line["choices"] else mcqa_system_prompt
                        query = format_query(line["question"], line["choices"])
                        model_output = parse_model_output_for_prm(line["model_output"])

                        messages = [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": query},
                            {"role": "assistant", "content": model_output}
                        ]

                        conversation_str = tokenizer.apply_chat_template(
                            messages, 
                            tokenize=False, 
                            add_generation_prompt=False
                        )

                        input_ids = tokenizer.encode(
                            conversation_str, 
                            return_tensors="pt", 
                        ).to(model.device)

                        outputs = model(input_ids=input_ids)

                        step_sep_id = tokenizer.encode("<extra_0>")[0]
                        token_masks = (input_ids == step_sep_id)
                        step_reward = make_step_rewards(outputs[0], token_masks)
                        prediction = next((i for i, score in enumerate(step_reward[0]) if score < THRESHOLD), -1)

                        output_dict = {
                            **{key: value for key, value in line.items()}, 
                            "prediction": str(prediction),
                            "step_reward": step_reward[0],
                        }

                        writer.write(output_dict)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate reward model (decoder)")
    parser.add_argument(
        "--model_name", 
        help="Path to the model or model identifier from huggingface.co/models",
        type=str,
        default="Qwen/Qwen2.5-Math-7B-PRM800K"
    )
    parser.add_argument("--config_path", help="Path to config of the Qwen PRM model.", type=str)
    args = parser.parse_args()
    qwen_prm_inference(**vars(args))