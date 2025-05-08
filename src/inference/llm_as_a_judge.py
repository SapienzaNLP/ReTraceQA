import os
import re
import yaml
import torch
import random
import torch
import jsonlines
import numpy as np
from argparse import ArgumentParser
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from loguru import logger
from tqdm import tqdm
from typing import List
from vllm import LLM, SamplingParams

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

def load_huggingface_model(model_path):

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, padding_side="left"
    )

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    return model, tokenizer

def create_prompt(
        question: str,
        choices: str,
        facts: str,
        answer: str,
        model_output: str, 
        system_instruction: str,
    ) -> List[dict]:

    if choices:
        user_content = (
            "The following is a commonsense reasoning problem composed of a question, a set of choices, the correct answer and a solution (split into paragraphs, enclosed with tags and indexed from 0):\n\n"
            "[Commonsense Problem]\n\n"
            f'Question:\n{question}\n\n'
            f'Choices:\n{choices}\n\n'
            f'Answer:\n{answer}\n\n'
            "[Solution]\n\n"
            f'{model_output}\n\n'
            "Your task is to review and critique the solution paragraph by paragraph. "
            "Once you identify a commonsense reasoning error in a paragraph, return the index of the paragraph "
            "where the earliest error occurs. Otherwise, return the index of -1 (which "
            "typically denotes 'not found').\n\n"
            "Please put your final answer (i.e., the index) in \\boxed{}."
        )
    else:
        user_content = (
            "The following is a commonsense reasoning problem composed of a yes/no question, a useful fact that can help answering the question, the correct answer and a solution (split into paragraphs, enclosed with tags and indexed from 0):\n\n"
            "[Commonsense Problem]\n\n"
            f'Question:\n{question}\n\n'
            f'Fact:\n{facts}\n\n'
            f'Answer:\n{answer}\n\n'
            "[Solution]\n\n"
            f'{model_output}\n\n'
            "Your task is to review and critique the solution paragraph by paragraph. "
            "Once you identify a commonsense reasoning error in a paragraph, return the index of the paragraph "
            "where the earliest error occurs. Otherwise, return the index of -1 (which "
            "typically denotes 'not found').\n\n"
            "Please put your final answer (i.e., the index) in \\boxed{}."
        )

    prompt_messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    return prompt_messages


def generate_data(
    model_name: str,
    config_path: str,
    device: str = "auto"
) -> None:

    config = load_config(config_path=config_path)

    seed = config["seed"]
    system_prompt = config["system_prompt"]
    input_dir = config["input_dir"]
    output_dir = config["output_dir"]

    set_seeds(seed)

    sampling_params = SamplingParams(**config["sampling_params"])

    llm = LLM(
        model=model_name, 
        gpu_memory_utilization=0.9, 
        max_model_len=4096, 
        tensor_parallel_size=4
    )

    output_dir = f'{output_dir}/{model_name.split("/")[-1]}/judge'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for input_file in os.listdir(input_dir):
        if input_file.endswith(".jsonl"):
            with jsonlines.open(os.path.join(input_dir, input_file), 'r') as f:
                output_path = os.path.join(output_dir, f'output_{input_file.split(".")[0]}_model_{model_name.split("/")[-1]}.jsonl')
                with jsonlines.open(output_path, 'w', flush=True) as writer:
                    for line in tqdm(f):
                        prompt = create_prompt(
                            question=line["question"],
                            choices=line["choices"],
                            facts=line["facts"],
                            answer=line["answer"],
                            model_output=line["model_output"],
                            system_instruction=system_prompt
                        )
                        outputs = llm.chat(prompt, sampling_params=sampling_params)
                        for output in outputs[0].outputs:
                            match = re.search(r"\\boxed\{(.*?)\}", output.text)
                            prediction = match.group(1) if match else ""
                            writer.write({
                                **{key: value for key, value in line.items()}, 
                                "prediction": prediction,
                            })


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate reward model (decoder)")
    parser.add_argument("--model_name", help="Path to the model checkpoint", type=str)
    parser.add_argument("--config_path", help="Path to the config")
    parser.add_argument("--device", help="device", type=str)
    args = parser.parse_args()
    generate_data(**vars(args))