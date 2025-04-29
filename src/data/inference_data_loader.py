import random
from abc import ABC, abstractmethod

import torch
from datasets import Dataset, load_dataset, concatenate_datasets
from transformers import set_seed
from typing_extensions import override

torch.manual_seed(42)
random.seed(42)
set_seed(42)


class InferenceDatasetLoader(ABC):
    def __init__(
        self, dataset_path: str, dataset_name: str, dataset_split: str, system_prompt:str
    ) -> None:
        self.dataset_path = dataset_path
        self.dataset_name = dataset_name
        self.dataset_split = dataset_split
        self.system_prompt = system_prompt

    @abstractmethod
    def format_dataset(self):
        raise NotImplementedError
    

class ARCLoader(InferenceDatasetLoader):
    def __init__(self, dataset_path, dataset_name, dataset_split, system_prompt):
        super().__init__(dataset_path, dataset_name, dataset_split, system_prompt)

        # name is used here

        self.ds = load_dataset(
            path=self.dataset_path, name=dataset_name, split=self.dataset_split
        )

    def _format_user_content(
        self, question: str, choices:list, **kwargs
    ) -> str:
        
        user_content = f"Question:\n{question}\n\nChoices:\n{'\n'.join(label + '. ' + text for label, text in zip(choices['label'], choices['text']))}"

        return user_content

    @override
    def format_dataset(self) -> Dataset:
        json_ds = []
        for line in self.ds:
            user_content = self._format_user_content(**line)
            json_ds.append(
                {
                    "prompt": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    "id": line["id"],
                    "question": line["question"],
                    "choices": line["choices"],
                    "answer": line["answerKey"]
                }
            )

        return Dataset.from_list(json_ds)


class CSQALoader(InferenceDatasetLoader):
    def __init__(self, dataset_path, dataset_name, dataset_split, system_prompt):
        super().__init__(dataset_path, dataset_name, dataset_split, system_prompt)

        # name is not used here

        self.ds = load_dataset(
            path=self.dataset_path, split=self.dataset_split
        )

    def _format_user_content(
        self, question: str, choices:list, **kwargs
    ) -> str:
        
        user_content = f"Question:\n{question}\n\nChoices:\n{'\n'.join(label + '. ' + text for label, text in zip(choices['label'], choices['text']))}"

        return user_content

    @override
    def format_dataset(self) -> Dataset:
        json_ds = []
        for line in self.ds:
            user_content = self._format_user_content(**line)
            json_ds.append(
                {
                    "prompt": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    "id": line["id"],
                    "question": line["question"],
                    "choices": line["choices"],
                    "answer": line["answerKey"]
                }
            )

        return Dataset.from_list(json_ds)
    

class OBQALoader(InferenceDatasetLoader):
    def __init__(self, dataset_path, dataset_name, dataset_split, system_prompt):
        super().__init__(dataset_path, dataset_name, dataset_split, system_prompt)

        # name is used here

        self.ds = load_dataset(
            path=self.dataset_path, name=dataset_name, split=self.dataset_split
        )

    def _format_user_content(
        self, question_stem: str, choices:list, **kwargs
    ) -> str:
        
        user_content = f"Question:\n{question_stem}\n\nChoices:\n{'\n'.join(label + '. ' + text for label, text in zip(choices['label'], choices['text']))}"

        return user_content

    @override
    def format_dataset(self) -> Dataset:
        json_ds = []
        for line in self.ds:
            user_content = self._format_user_content(**line)
            json_ds.append(
                {
                    "prompt": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    "id": line["id"],
                    "question": line["question_stem"],
                    "choices": line["choices"],
                    "facts": line["fact1"],
                    "answer": line["answerKey"]
                }
            )

        return Dataset.from_list(json_ds)
    

class QASCLoader(InferenceDatasetLoader):
    def __init__(self, dataset_path, dataset_name, dataset_split, system_prompt):
        super().__init__(dataset_path, dataset_name, dataset_split, system_prompt)

        # name is not used here

        self.ds = load_dataset(
            path=self.dataset_path, split=self.dataset_split
        )

    def _format_user_content(
        self, question: str, choices:list, **kwargs
    ) -> str:
        
        user_content = f"Question:\n{question}\n\nChoices:\n{'\n'.join(label + '. ' + text for label, text in zip(choices['label'], choices['text']))}"

        return user_content

    @override
    def format_dataset(self) -> Dataset:
        json_ds = []
        for line in self.ds:
            user_content = self._format_user_content(**line)
            json_ds.append(
                {
                    "prompt": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    "id": line["id"],
                    "question": line["question"],
                    "choices": line["choices"],
                    "answer": line["answerKey"]
                }
            )

        return Dataset.from_list(json_ds)
    

class SQALoader(InferenceDatasetLoader):
    def __init__(self, dataset_path, dataset_name, dataset_split, system_prompt):
        super().__init__(dataset_path, dataset_name, dataset_split, system_prompt)

        # name is not used here

        self.ds = load_dataset(
            path=self.dataset_path, split=self.dataset_split
        )

    def _format_user_content(self, question: str, **kwargs) -> str:
        user_content = f"Question:\n{question}"
        return user_content

    @override
    def format_dataset(self) -> Dataset:
        json_ds = []
        for line in self.ds:
            user_content = self._format_user_content(**line)
            json_ds.append(
                {
                    "prompt": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    "id": line["qid"],
                    "question": line["question"],
                    "facts": line["facts"],
                    "answer": line["answer"]
                }
            )

        return Dataset.from_list(json_ds)

DATASET_TO_LOADER = {
    "ai2_arc": ARCLoader,
    "commonsense_qa": CSQALoader,
    "openbookqa": OBQALoader,
    "qasc": QASCLoader,
    "StrategyQA": SQALoader,
}
