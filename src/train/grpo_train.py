from argparse import ArgumentParser

from typing import List, Dict
import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from src.data.data_loader import DATASET_TO_LOADER
from src.data.utils import extract_prompt

def reward_func(
        prompts: List[List[Dict]], 
        completions: List[List[Dict]],
        answer: List[str], 
        **kwargs
    ) -> List[float]:

    rewards = []
    gold_output = answer[0]
    reasoning_correctness = gold_output.split("Reasoning Correctness: ")[1].split("\n\n")[0]
    step_correctness = None if "correct" in reasoning_correctness else gold_output.split("Step number: ")[1].split("\n\n")[0]
    for completion in completions:
        assistant_output = completion[0]["content"]
        if f'Reasoning Correctness: {reasoning_correctness}' in assistant_output:
            if reasoning_correctness == "correct":
                rewards.append(1.0)
            else:
                if f'Step number: {step_correctness}' in assistant_output:
                    rewards.append(1.0)
                else:
                    rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards

def grpo(
    model_name: str,
    prompt_path: str,
    prompt_id: int,
    dataset_path: str,
    dataset_name: str,
    dataset_split: str,
    output_dir: str,
) -> None:

    prompt_obj = extract_prompt(prompt_path, prompt_id)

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
        attn_implementation="flash_attention_2",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token_id = tokenizer.bos_token_id

    training_args = GRPOConfig(
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=2,
        num_generations=2,
        # use_vllm=True,
        do_eval=True,
        eval_strategy="epoch",
        num_train_epochs=1,
        max_completion_length=640,
        save_strategy="steps",
        save_steps=100,
        metric_for_best_model="eval_loss",
        learning_rate=2e-5,
        report_to="wandb",
        run_name=f'grpo-{dataset_alias}-{model_name}',
        logging_steps=1,
        output_dir=output_dir,
    )

    peft_config = LoraConfig(
        r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        task_type="CAUSAL_LM",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        reward_funcs=reward_func,
        args=training_args,
        peft_config=peft_config,
    )

    trainer.train()


if __name__ == "__main__":
    parser = ArgumentParser(description="Train a model with GRPO")
    parser.add_argument("--model_name", help="Path to the model", type=str)
    parser.add_argument("--prompt_path", help="Path to the prompt file", type=str)
    parser.add_argument("--prompt_id", help="Prompt ID", type=int)
    parser.add_argument("--dataset_path", help="Dataset path to use", type=str)
    parser.add_argument("--dataset_name", help="Dataset name to use", type=str)
    parser.add_argument("--dataset_split", help="Dataset split to use", type=str)
    parser.add_argument(
        "--output_dir", help="Path to the output directory", type=str, default="runs"
    )
    args = parser.parse_args()
    grpo(**vars(args))
