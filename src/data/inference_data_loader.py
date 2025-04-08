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


class GSM8KLoader(InferenceDatasetLoader):
    def __init__(self, dataset_path, dataset_name, dataset_split, system_prompt):
        super().__init__(dataset_path, dataset_name, dataset_split, system_prompt)
        self.ds = load_dataset(
            path=self.dataset_path, name=self.dataset_name, split=self.dataset_split
        )

    def _format_user_content(
        self, question: str, **kwargs
    ) -> str:
        return question

    def _format_assistant_content(
        self,
        answer: str,
        **kwargs,
    ) -> str:
        return answer

    @override
    def format_dataset(self) -> Dataset:
        json_ds = []
        for line in self.ds:
            user_content = self._format_user_content(**line)
            assistant_content = self._format_assistant_content(**line)
            json_ds.append(
                {
                    "prompt": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    "question": user_content,
                    "answer": assistant_content
                }
            )

        return Dataset.from_list(json_ds)

class MATHLoader(InferenceDatasetLoader):
    def __init__(self, dataset_path, dataset_name, dataset_split, system_prompt):
        super().__init__(dataset_path, dataset_name, dataset_split, system_prompt)

        domains = [
            "algebra",
            "counting_and_probability",
            "geometry",
            "intermediate_algebra",
            "number_theory",
            "prealgebra",
            "precalculus"
        ]

        dss = []

        for domain in domains:
            dss.append(load_dataset(
                path=self.dataset_path, name=domain, split=self.dataset_split
            ))
        
        self.ds = concatenate_datasets(dss)

    def _format_user_content(
        self, problem: str, **kwargs
    ) -> str:
        return problem

    def _format_assistant_content(
        self,
        solution: str,
        **kwargs,
    ) -> str:
        return solution

    @override
    def format_dataset(self) -> Dataset:
        json_ds = []
        for line in self.ds:
            user_content = self._format_user_content(**line)
            assistant_content = self._format_assistant_content(**line)
            json_ds.append(
                {
                    "prompt": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    "question": user_content,
                    "answer": assistant_content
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
    "gsm8k": GSM8KLoader,
    "hendrycks_math": MATHLoader,
    "commonsense_qa": CSQALoader,
    "qasc": QASCLoader,
    "StrategyQA": SQALoader,
}
