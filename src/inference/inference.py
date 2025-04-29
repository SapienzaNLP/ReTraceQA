import os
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
from src.data.inference_data_loader import DATASET_TO_LOADER
from vllm import LLM, SamplingParams

# os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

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


def generate_data(
    model_name: str,
    config_path: str,
    limit_samples: str,
    device: str
) -> None:

    config = load_config(config_path=config_path)

    seed = config["seed"]
    dataset_path = config["dataset"]["path"]
    dataset_name = config["dataset"]["name"]
    dataset_split = config["dataset"]["split"]
    system_prompt = config["system_prompt"]
    output_dir = config["output_dir"]

    set_seeds(seed)

    dataset_alias = dataset_path.split("/")[-1]
    data_loader = DATASET_TO_LOADER[dataset_alias](
        dataset_path=dataset_path,
        dataset_name=dataset_name,
        dataset_split=dataset_split,
        system_prompt=system_prompt,
    )

    dataset = data_loader.format_dataset()

    sampling_params = SamplingParams(**config["sampling_params"])

    llm = LLM(
        model=model_name, 
        gpu_memory_utilization=0.9, 
        max_model_len=4096, 
        device=device
    )

    # llm, tokenizer = load_huggingface_model(model_name)
    # sampling_params = config["sampling_params"]
    
    if not os.path.exists(f"{output_dir}/{dataset_alias}/{dataset_split}"):
        os.makedirs(f"{output_dir}/{dataset_alias}/{dataset_split}")

    output_path_jsonl = f"{output_dir}/{dataset_alias}/{dataset_split}/{model_name.split("/")[-1]}.jsonl"

    with jsonlines.open(output_path_jsonl, "w") as f_json:

        for i, line in tqdm(enumerate(dataset), total=len(dataset)):
            if i == limit_samples:
                break
            outputs = llm.chat(line["prompt"], sampling_params=sampling_params)
            for output in outputs[0].outputs:
                f_json.write({
                    "dataset_index": line["id"],
                    "generation_index": output.index,
                    "question": line["question"],
                    "choices": line["choices"] if "choices" in line else None,
                    "facts": line["facts"] if "facts" in line else None,
                    "answer": line["answer"],
                    "model_output": output.text
                })

            # input_ids = tokenizer.apply_chat_template(
            #     line["prompt"], 
            #     return_tensors="pt",
            #     add_generation_prompt=True
            # ).to(llm.device)

            # # Generate text using the model.
            # model_outputs = llm.generate(
            #     input_ids=input_ids,
            #     max_new_tokens=sampling_params["max_new_tokens"],
            #     pad_token_id=tokenizer.pad_token_id,
            #     do_sample=sampling_params["do_sample"],
            #     temperature=sampling_params["temperature"],
            #     num_return_sequences=sampling_params["num_return_sequences"],
            #     output_scores=True,
            #     return_dict_in_generate=True,
            # )

            # for i, output in enumerate(model_outputs.sequences):
            #     generated_text = tokenizer.decode(
            #         output[input_ids.shape[1] :],
            #         skip_special_tokens=True,
            #     )
            #     f_json.write({
            #         "dataset_index": line["id"],
            #         "generation_index": i,
            #         "question": line["question"],
            #         "choices": line["choices"] if "choices" in line else None,
            #         "facts": line["facts"] if "facts" in line else None,
            #         "answer": line["answer"],
            #         "model_output": generated_text
            #     })


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate reward model (decoder)")
    parser.add_argument("--model_name", help="Path to the model checkpoint", type=str)
    parser.add_argument("--config_path", help="Path to the config")
    parser.add_argument("--limit_samples", help="Limit samples", type=int, default=None)
    parser.add_argument("--device", help="device", type=str)
    args = parser.parse_args()
    generate_data(**vars(args))