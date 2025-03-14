from typing import List, Dict, Any
import torch
from transformers import DataCollatorForLanguageModeling, DataCollatorWithPadding

class RewardModelDecoderCollator(DataCollatorForLanguageModeling):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, mlm=False, **kwargs)

        self.correct_ids = self.tokenizer.encode(
            "Reasoning Correctness: correct", 
            add_special_tokens=False,
            return_tensors="pt"
        )[0]
        self.incorrect_ids = self.tokenizer.encode(
            "Reasoning Correctness: incorrect", 
            add_special_tokens=False,
            return_tensors="pt"
        )[0]
        self.wrong_ids = self.tokenizer.encode(
            "Reasoning Correctness: wrong", 
            add_special_tokens=False,
            return_tensors="pt"
        )[0]

    def __call__(self, examples: List[Dict]) -> Dict[str, torch.Tensor]:

        batch = super().torch_call(examples)

        for i in range(len(examples)):

            input_ids = batch["input_ids"][i]
            batch["attention_mask"][i, :] = 1
            batch["labels"][i, :] = -100

            pattern_found = False
            for assistant_content_ids in [self.correct_ids, self.incorrect_ids, self.wrong_ids]:
                for j in range(len(input_ids) - len(assistant_content_ids) + 1):
                    if torch.equal(input_ids[j:j+len(assistant_content_ids)], assistant_content_ids):
                        batch["attention_mask"][i, j:j+len(assistant_content_ids) + 1] = 1
                        batch["labels"][i, j:j+len(assistant_content_ids) + 1] = torch.Tensor(input_ids[j:j+len(assistant_content_ids) + 1])
                        pattern_found = True
                        break
                if pattern_found:
                    break

        return batch


class RewardModelEncoderCollator(DataCollatorWithPadding):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:

        batch = super().__call__(features)
        return batch