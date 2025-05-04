import os
import yaml
import jsonlines
from tqdm import tqdm
from argparse import ArgumentParser
from typing import Optional, List
from transformers import AutoTokenizer

MAX_BATCH_TOKENS = 700000


def create_gpt_prompt(
        question: str,
        choices: str,
        facts: str,
        answer: str,
        model_output: str, 
        model_name: str,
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
            "A paragraph contains an error if:\n"
            "   - It uses incorrect facts or assumptions\n"
            "   - It draws invalid logical inferences\n"
            "   - It misinterprets the question or prior context\n"
            "   - It hallucinates information not inferable from the input\n"
            "   - It uses incoherent or contradictory reasoning\n"
            "   - It performs invalid calculations\n\n"
            "A paragraph does not contain an error if:\n"
            "   - It includes minor grammatical or stylistic issues\n"
            "   - Unusual phrasing that doesn't affect meaning\n"
            "   - Redundant or verbose reasoning that remains logically sound\n\n"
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
            "A paragraph contains an error if:\n"
            "   - It uses incorrect facts or assumptions\n"
            "   - It draws invalid logical inferences\n"
            "   - It misinterprets the question or prior context\n"
            "   - It hallucinates information not inferable from the input\n"
            "   - It uses incoherent or contradictory reasoning\n"
            "   - It performs invalid calculations\n\n"
            "A paragraph does not contain an error if:\n"
            "   - It includes minor grammatical or stylistic issues\n"
            "   - Unusual phrasing that doesn't affect meaning\n"
            "   - Redundant or verbose reasoning that remains logically sound\n\n"
            "Please put your final answer (i.e., the index) in \\boxed{}."
        )

    if "o1" in model_name:
        prompt_messages = [{"role": "user", "content": user_content}]
    else:
        prompt_messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content}
        ]
    return prompt_messages


def load_config(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def create_batch(
    config_path: str,
    input_path: str,
    output_dir: str,
    limit_samples: Optional[int] = None,
):
    
    config = load_config(config_path=config_path)

    model_name = config["model_name"]
    generation_config = config["generation_config"]
    system_instruction = config["system_instruction"]

    dataset_name = input_path.split("/")[-1].split(".")[0]

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    all_samples = []
    with jsonlines.open(input_path, "r") as fin:
        for line in fin:
            all_samples.append(line)
    
    ## Using a tokenizer to estimate the upper bound of maximum tokens in a batch.
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

    sample_buffer = []
    token_buffer, start, end = 0, 0, 0
    for i, line in tqdm(enumerate(all_samples), total=len(all_samples)):
        dataset_index = line["dataset_index"]
        generation_index = line["generation_index"]
        question = line["question"]
        choices = line["choices"]
        facts = line["facts"]
        answer = line["answer"]
        model_output = line["model_output"]
        messages = create_gpt_prompt(
            question=question,
            choices=choices,
            facts=facts,
            answer=answer,
            model_output=model_output,
            model_name=model_name,
            system_instruction=system_instruction
        )
        request_id = f'request-{dataset_index}-{generation_index}'

        input_ids = tokenizer.apply_chat_template(messages, return_tensors="pt")[0]
        token_buffer += len(input_ids)

        if "o1" in model_name or "o3" in model_name:
            request = {
                "custom_id": request_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model_name,
                    "messages": messages,
                    "temperature": generation_config["temperature"],
                    "max_completion_tokens": generation_config["max_completion_tokens"]
                }
            }
        else:
            request = {
                "custom_id": request_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model_name,
                    "messages": messages,
                    "temperature": generation_config["temperature"],
                    "max_tokens": generation_config["max_tokens"]
                }
            }

        sample_buffer.append(request)
        end = i

        if token_buffer > MAX_BATCH_TOKENS:
            output_path = os.path.join(
                output_dir, 
                f"batch_api_data_{dataset_name}_range_{start}_{end}_model_{model_name}.jsonl"
            )
            start = end
            with jsonlines.open(output_path, "w") as fout:
                for sample in sample_buffer:
                    fout.write(sample)
            sample_buffer = []
            token_buffer = 0
            
        if i == limit_samples:
            output_path = os.path.join(
                output_dir, 
                f"batch_api_data_{dataset_name}_range_{start}_{end}_model_{model_name}.jsonl"
            )
            start = end
            with jsonlines.open(output_path, "w") as fout:
                for sample in sample_buffer:
                    fout.write(sample)
            sample_buffer = []
            token_buffer = 0
            break

    output_path = os.path.join(
        output_dir, 
        f"batch_api_data_{dataset_name}_range_{start}_{end}_model_{model_name}.jsonl"
    )
    with jsonlines.open(output_path, "w") as fout:
        for sample in sample_buffer:
            fout.write(sample)

if __name__ == "__main__":
    parser = ArgumentParser(description="Create batches for GPT APIs.")
    parser.add_argument("--config_path", type=str, required=True, help="Path to the GPT config.")
    parser.add_argument("--input_path", type=str, required=True, help="Path containing the input data.")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to save the batches.")
    parser.add_argument("--limit_samples", type=int, required=False, help="Maximum number of elements to consider.")
    args = parser.parse_args()
    create_batch(**vars(args))