from argparse import ArgumentParser

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from src.data.data_loader import DATASET_TO_LOADER
from src.data.utils import extract_prompt


def sft(
    model_name: str,
    prompt_path: str,
    dataset_path: str,
    dataset_name: str,
    dataset_split: str,
    output_dir: str,
) -> None:

    prompt_obj = extract_prompt(prompt_path)

    dataset_alias = dataset_path.split("/")[-1]
    data_loader = DATASET_TO_LOADER[dataset_alias](
        dataset_path=dataset_path,
        dataset_name=dataset_name,
        dataset_split=dataset_split,
        prompt_obj=prompt_obj,
    )

    dataset = data_loader.format_dataset()

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token_id = tokenizer.bos_token_id

    training_args = SFTConfig(
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        do_eval=True,
        eval_strategy="epoch",
        num_train_epochs=15,
        save_strategy="best",
        metric_for_best_model="eval_loss",
        output_dir=output_dir,
    )

    peft_config = LoraConfig(
        r=32,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules="all-linear",
        modules_to_save=["lm_head", "embed_tokens"],
        task_type="CAUSAL_LM",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        args=training_args,
        peft_config=peft_config,
    )

    trainer.train()


if __name__ == "__main__":
    parser = ArgumentParser(description="Train a model with SFT")
    parser.add_argument("--model_name", help="Path to the model", type=str)
    parser.add_argument("--prompt_path", help="Path to the prompt file", type=str)
    parser.add_argument("--dataset_path", help="Dataset path to use", type=str)
    parser.add_argument("--dataset_name", help="Dataset name to use", type=str)
    parser.add_argument("--dataset_split", help="Dataset split to use", type=str)
    parser.add_argument(
        "--output_dir", help="Path to the output directory", type=str, default="runs"
    )
    args = parser.parse_args()
    sft(**vars(args))
