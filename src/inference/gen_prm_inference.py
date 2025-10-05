import os
import re
import torch
import random
import numpy as np
import yaml
from transformers import set_seed
import jsonlines
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from tqdm import tqdm
from argparse import ArgumentParser

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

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


def extract_steps(model_output: str):
    steps = []
    pattern = r"<paragraph_(\d+)>\n(.*?)\n</paragraph_(\d+)>"
    matches = re.finditer(pattern, model_output, re.DOTALL)
    for match in matches:
        steps.append(match.group(2))
    return steps


def gen_prm_inference(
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

    model = LLM(
        model=model_name,
        gpu_memory_utilization=0.7,
        max_model_len=8192,
        tensor_parallel_size=2,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    sampling_params = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        max_tokens=8192,
        top_k=20,
        repetition_penalty=1.0
    )

    for input_file in os.listdir(input_dir):
        if input_file.endswith(".jsonl"):
            with jsonlines.open(os.path.join(input_dir, input_file), 'r') as f:
                output_path = os.path.join(output_dir, f'output_{input_file.split(".")[0]}_model_{model_name.split("/")[-1]}.jsonl')
                with jsonlines.open(output_path, 'w') as writer:
                    for line in tqdm(f):
                        system_prompt = "You are a commonsense and multi-hop reasoning teacher. Your task is to review and critique the paragraphs in solution step by step."
                        query = format_query(line["question"], line["choices"])
                        steps = extract_steps(line["model_output"])
                        prediction = "-1"
                        messages = [{"role": "system", "content": system_prompt}]
                        for i, step in enumerate(steps):
                            if i == 0:
                                messages.append({"role": "user", "content": query + "\n\n" + step})
                            else:
                                messages.append({"role": "user", "content": step})
                    
                            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                            outputs = model.generate(prompt, sampling_params)
                            generated_text = outputs[0].outputs[0].text

                            match = re.search(r'\\boxed\{(Yes|No)\}', generated_text)
                            answer = match.group(1) if match else None
                            if answer == "No":
                                prediction = str(i)
                            else:
                                messages.append({"role": "assistant", "content": generated_text})

                        output_dict = {
                            **{key: value for key, value in line.items()}, 
                            "prediction": prediction,
                        }

                        writer.write(output_dict)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate reward model (decoder)")
    parser.add_argument(
        "--model_name", 
        help="Path to the model or model identifier from huggingface.co/models",
        type=str,
        default="GenPRM/GenPRM-7B"
    )
    parser.add_argument("--config_path", help="Path to config of the GenPRM model.", type=str)
    args = parser.parse_args()
    gen_prm_inference(**vars(args))