from typing import List, Dict
import torch
from transformers import PreTrainedTokenizerBase, DataCollatorForLanguageModeling

class RewardModelCollator(DataCollatorForLanguageModeling):
    """
    A simple example data collator that:
      1) Builds a conversation string: system + user + assistant
      2) Tokenizes that string
      3) Sets labels = input_ids.clone(), but masks out system/user tokens with -100
    """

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
        """
        Each 'example' is assumed to have keys:
          - 'system'
          - 'user'
          - 'assistant'
        or you can adapt to your actual data format.
        """
        batch = super().torch_call(examples)

        input_ids_list = []
        label_ids_list = []
        attention_masks = []

        # Convert examples from Dict[str, List[List[int]]] to List[Dict[str, List[int]]]
        for i in range(len(examples)):
            # 2) Tokenize
            # tokenized = self.tokenizer.apply_chat_template(
            #     ex,
            #     return_tensors="pt",
            #     tokenize=True,
            #     add_special_tokens=True,
            # )

            input_ids = batch["input_ids"][i]
            batch["attention_mask"][i, :] = 1
            batch["labels"][i, :] = -100

            # assistant_content_ids = self.tokenizer.encode(
            #     ex[-1]["content"], 
            #     add_special_tokens=False, 
            #     return_tensors="pt"
            # )
            # Find the location of assistant_content_ids in input_ids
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