import argparse
import csv
import json
import os
from typing import Union

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_huggingface_model(model_path: str):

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


def extract_prompt(prompt_file: str, prompt_id: int = None):
    with open(prompt_file) as f:
        prompt = json.load(f)

    if isinstance(prompt, list) and prompt_id is not None:
        prompt = [p for p in prompt if p["id"] == prompt_id][0]

    return prompt


def generate_outputs(
    llm: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_obj: Union[dict, list],
    output_path: str,
):

    with open(output_path, "w") as f:
        # use csv writer
        writer = csv.writer(f, delimiter="\t")

        header = [
            "prompt",
            "model_output1",
            "model_output2",
            "model_output3",
            "model_output4",
            "model_output5",
        ]
        writer.writerow(header)

        if isinstance(prompt_obj, dict):
            prompt_obj = [prompt_obj]

        for i, prompt in tqdm(enumerate(prompt_obj)):

            system_prompt = prompt["system_prompt"]
            user_prompt = prompt["user_prompt"]
            generation_config = prompt["generation_config"]

            prompt_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            input_ids = tokenizer.apply_chat_template(
                prompt_messages, return_tensors="pt", add_generation_prompt=True
            ).to(llm.device)

            # Generate text using the model.
            model_outputs = llm.generate(
                input_ids=input_ids,
                pad_token_id=tokenizer.pad_token_id,
                max_new_tokens=generation_config["max_new_tokens"],
                num_beams=generation_config["num_beams"],  # Beam search parameter
                num_return_sequences=generation_config[
                    "num_return_sequences"
                ],  # Optional: return multiple beams
                output_scores=True,
                return_dict_in_generate=True,
            )

            generated_texts = [
                tokenizer.decode(
                    output[input_ids[0].shape[0] :], skip_special_tokens=True
                )
                for output in model_outputs.sequences
            ]

            writer.writerow(
                [
                    user_prompt,
                    generated_texts[0],
                    generated_texts[1],
                    generated_texts[2],
                    generated_texts[3],
                    generated_texts[4],
                ]
            )


def main(
    model_path: str,
    prompt_file: str,
    prompt_id: int,
    output_dir: str,
):

    llm, tokenizer = load_huggingface_model(model_path)
    prompt_obj = extract_prompt(prompt_file, prompt_id)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_path = os.path.join(output_dir, f"model={model_path.split("/")[1]}.tsv")

    generate_outputs(
        llm=llm,
        tokenizer=tokenizer,
        prompt_obj=prompt_obj,
        output_path=output_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate output from a model")
    parser.add_argument("--model_path", help="Path to the model")
    parser.add_argument(
        "--prompt_file",
        help="Path to the prompt file",
        type=str,
        default="prompts/test.json",
    )
    parser.add_argument(
        "--prompt_id", help="ID of the prompt to use", type=int, default=None
    )
    parser.add_argument(
        "--output_dir", help="Path to the output directory", type=str, default="outputs"
    )
    args = parser.parse_args()
    main(**vars(args))
