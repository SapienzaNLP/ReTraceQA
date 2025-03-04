import torch
import statistics as stats
from argparse import ArgumentParser
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.data.data_loader import DATASET_TO_LOADER
from src.data.utils import extract_prompt

def sft(
        model_name: str,
        adapter_path: str,
        prompt_path: str, 
        dataset_path: str,
        dataset_name: str,
        dataset_split: str,
        output_dir: str
    ) -> None:

    prompt_obj = extract_prompt(prompt_path)

    dataset_alias = dataset_path.split("/")[-1]
    data_loader = DATASET_TO_LOADER[dataset_alias](
        dataset_path=dataset_path,
        dataset_name=dataset_name,
        dataset_split=dataset_split,
        prompt_obj=prompt_obj
    )

    dataset = data_loader.format_dataset()["test"]

    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    model.load_adapter(adapter_path)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    all_golds = []
    all_outputs = []
    for line in dataset:
        all_golds.append(line["messages"][-1]["content"].split("Correctness: ")[1].strip())
        inputs = tokenizer.apply_chat_template(
            line["messages"][:-1],
            return_tensors="pt",
            tokenize=True,
            add_generation_prompt=True
        ).to(model.device)

        model_outputs = model.generate(
            input_ids=inputs,
            max_new_tokens=512,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
        )

        generated_text = tokenizer.decode(
            model_outputs.sequences[0][inputs[0].shape[0] :],
            skip_special_tokens=True,
        )
        all_outputs.append(generated_text.split("Correctness: ")[1].strip())
    stats.mean([1 if g == o else 0 for g, o in zip(all_golds, all_outputs)])

if __name__ == "__main__":
    parser = ArgumentParser(description='Generate output from a model')
    parser.add_argument('--model_name', help='Path to the model', type=str)
    parser.add_argument('--adapter_path', help='Path to the adapter', type=str)
    parser.add_argument('--prompt_path', help='Path to the prompt file', type=str)
    parser.add_argument('--dataset_path', help='Dataset path to use', type=str)
    parser.add_argument('--dataset_name', help='Dataset name to use', type=str)
    parser.add_argument('--dataset_split', help='Dataset split to use', type=str)
    parser.add_argument('--output_dir', help='Path to the output directory', type=str, default="evaluation")
    args = parser.parse_args()
    sft(**vars(args))