import torch
from src.models.configuration_qwen2_rm import Qwen2RMConfig
from src.models.modeling_qwen2_rm import Qwen2ForProcessRewardModel
import torch.nn.functional as F
from transformers import AutoTokenizer, Trainer, TrainingArguments
from argparse import ArgumentParser
import yaml
from datasets import load_dataset
from transformers import DataCollatorForTokenClassification


def load_config(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def construct_tokenize_and_align_labels(tokenizer):
    def tokenize_and_align_labels(examples):
        conversations = []

        for problem, steps in zip(examples["problem"], examples['steps']):
            messages = [
                {"role": "system", "content": ""},
                {"role": "user", "content": problem},
                {"role": "assistant", "content": "<extra_0>".join(steps) + "<extra_0>"},
            ]
            conversation_str = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=False
            )
            conversations.append(conversation_str)

        tokenized_inputs = tokenizer(conversations, truncation=True)

        step_sep_id = tokenizer.encode("<extra_0>")[0]

        labels = []

        for batch_idx, input_ids in enumerate(tokenized_inputs["input_ids"]):
            label_ids = []
            token_masks = torch.Tensor(input_ids) == step_sep_id

            step_count = 0
            for i, mask in enumerate(token_masks):
                if not mask:
                    label_ids.append(-100)
                else:
                    if step_count == examples["label"][batch_idx]:
                        label_ids.append(1)
                    else:
                        label_ids.append(0)
                    step_count += 1

            labels.append(label_ids)  
            
        tokenized_inputs["labels"] = labels
        return tokenized_inputs

    return tokenize_and_align_labels


def main(
    config_path
):
    # load config
    # config = load_config(config_path=config_path)

    # load dataset
    ds = load_dataset("Qwen/ProcessBench")["gsm8k"]

    print(ds)

    ## preprocess dataset

    # load tokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

    # add separator token
    tokenizer.add_tokens(["<extra_0>"], special_tokens=True)

    tokenized_ds = ds.map(construct_tokenize_and_align_labels(tokenizer), batched=True)

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    # load model

    model = Qwen2ForProcessRewardModel.from_pretrained("Qwen/Qwen2.5-7B-Instruct").to("cuda:0")
    model.resize_token_embeddings(tokenizer.vocab_size)

    # training
    training_args = TrainingArguments(
        output_dir="my_awesome_wnut_model",
        learning_rate=2e-5,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=2,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        push_to_hub=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        eval_dataset=tokenized_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()



if __name__ == "__main__":
    parser = ArgumentParser(description="Train reward model (decoder)")
    parser.add_argument("--config_path", help="Path to the config")
    args = parser.parse_args()
    main(**vars(args))