import os
import yaml
import jsonlines
from tqdm import tqdm
from openai import OpenAI
from argparse import ArgumentParser
from typing import Optional, List
from transformers import AutoTokenizer


def create_deepseek_prompt(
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

    prompt_messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]

    return prompt_messages


def load_config(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def deepseek_inference(
    config_path: str,
    input_path: str,
    output_dir: str,
    limit_samples: Optional[int] = None,
):
    
    config = load_config(config_path=config_path)

    model = config["model"]
    generation_config = config["generation_config"]
    system_instruction = config["system_instruction"]
    api_key = config["api_key"]

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    dataset_name = input_path.split("/")[-1].split(".")[0]

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_path = os.path.join(
        output_dir, 
        f"output_{dataset_name}_model_{model}.jsonl"
    )

    all_samples = []
    with jsonlines.open(input_path, "r") as fin:
        for line in fin:
            all_samples.append(line)
    
    chat_tokenizer_dir = "api/deepseek/deepseek_v3_tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(chat_tokenizer_dir)

    total_input_tokens = 0
    total_output_tokens = 0
    with jsonlines.open(output_path, "w") as fout:
        for i, line in tqdm(enumerate(all_samples), total=len(all_samples)):
            if i == limit_samples:
                break
            dataset_index = line["dataset_index"]
            generation_index = line["generation_index"]
            question = line["question"]
            choices = line["choices"]
            facts = line["facts"]
            answer = line["answer"]
            model_output = line["model_output"]
            messages = create_deepseek_prompt(
                question=question,
                choices=choices,
                facts=facts,
                answer=answer,
                model_output=model_output,
                system_instruction=system_instruction
            )

            request_id = f'request-{dataset_index}-{generation_index}'
            input_ids = tokenizer.apply_chat_template(messages, return_tensors="pt")[0]
            total_input_tokens += len(input_ids)

            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=generation_config["max_tokens"],
                temperature=generation_config["temperature"],
                stream=False
            )

            response = response.to_dict()
            response["request_id"] = request_id

            output_content = f'{response["choices"][0]["message"]["reasoning_content"]} {response["choices"][0]["message"]["content"]}'
            output_ids = tokenizer.encode(output_content)
            total_output_tokens += len(output_ids)

            fout.write(response)

    print(f"Total Input Tokens: {total_input_tokens}")
    print(f"Total Output Tokens: {total_output_tokens}")
            

if __name__ == "__main__":
    parser = ArgumentParser(description="Create batches for GPT APIs.")
    parser.add_argument("--config_path", type=str, required=True, help="Path to the GPT config.")
    parser.add_argument("--input_path", type=str, required=True, help="Path containing the input data.")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to save the batches.")
    parser.add_argument("--limit_samples", type=int, required=False, help="Maximum number of elements to consider.")
    args = parser.parse_args()
    deepseek_inference(**vars(args))