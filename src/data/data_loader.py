import ast
import random
from abc import ABC, abstractmethod

import torch
from datasets import Dataset, load_dataset
from transformers import set_seed
from typing_extensions import override

torch.manual_seed(42)
random.seed(42)
set_seed(42)


class DatasetLoader(ABC):
    def __init__(
        self, dataset_path: str, dataset_name: str, dataset_split: str, system_prompt:str, test_size: float, seed: str
    ) -> None:
        self.dataset_path = dataset_path
        self.dataset_name = dataset_name
        self.dataset_split = dataset_split
        self.system_prompt = system_prompt
        self.test_size = test_size
        self.seed = seed
        self.ds = load_dataset(
            path=self.dataset_path, name=self.dataset_name, split=self.dataset_split
        )

    @abstractmethod
    def format_dataset(self):
        raise NotImplementedError


class GSM8KLoader(DatasetLoader):
    def __init__(self, dataset_path, dataset_name, dataset_split, system_prompt, test_size, seed):
        super().__init__(dataset_path, dataset_name, dataset_split, system_prompt, test_size, seed)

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
                    "answer": assistant_content
                }
            )
        hf_ds = Dataset.from_list(json_ds).train_test_split(test_size=self.test_size, seed=self.seed)
        return hf_ds

class MATHLoader(DatasetLoader):
    def __init__(self, dataset_path, dataset_name, dataset_split, system_prompt, test_size, seed):
        super().__init__(dataset_path, dataset_name, dataset_split, system_prompt, test_size, seed)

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
                    "answer": assistant_content
                }
            )
        hf_ds = Dataset.from_list(json_ds).train_test_split(test_size=self.test_size, seed=self.seed)
        return hf_ds

class MrGSM8KLoader(DatasetLoader):
    def __init__(self, dataset_path, dataset_name, dataset_split, prompt_obj):
        super().__init__(dataset_path, dataset_name, dataset_split, prompt_obj)

    def _format_user_content(
        self, question: str, model_output_steps: list, **kwargs
    ) -> str:

        if isinstance(model_output_steps, str):
            model_output_steps = ast.literal_eval(model_output_steps)

        parsed_model_output_step = "\n".join(model_output_steps)
        user_content_string = (
            f"Question:\n{question}\n\nModel Output:\n{parsed_model_output_step}"
        )
        return user_content_string

    def _format_assistant_content(
        self,
        model_output_solution_correctness: str,
        model_output_solution_first_error_step: float,
        model_output_solution_first_error_reason: str,
        **kwargs,
    ) -> str:

        if "wrong" in model_output_solution_correctness:
            assistant_content_string = f"Reasoning Correctness: {model_output_solution_correctness}\n\nStep number: {str(int(model_output_solution_first_error_step))}\n\nError Explanation:\n\n{model_output_solution_first_error_reason}"
        else:
            assistant_content_string = (
                f"Reasoning Correctness: {model_output_solution_correctness}"
            )
        return assistant_content_string

    @override
    def format_dataset(self) -> Dataset:
        json_ds = []
        for line in self.ds:
            user_content = self._format_user_content(**line)
            assistant_content = self._format_assistant_content(**line)
            if self.prompt_obj["is_grpo"]:
                json_ds.append(
                    {
                        "prompt": [
                            {"role": "system", "content": self.prompt_obj["system_prompt"]},
                            {"role": "user", "content": user_content}
                        ],
                        "answer": assistant_content
                    }
                )
            else:
                json_ds.append(
                    {
                        "messages": [
                            {"role": "system", "content": self.prompt_obj["system_prompt"]},
                            {"role": "user", "content": user_content},
                            {"role": "assistant", "content": assistant_content},
                        ]
                    }
                )
        hf_ds = Dataset.from_list(json_ds).train_test_split(test_size=0.2, seed=42)
        return hf_ds


class MrBenLoader(DatasetLoader):
    def __init__(self, dataset_path, dataset_name, dataset_split, prompt_obj):
        super().__init__(dataset_path, dataset_name, dataset_split, prompt_obj)

    def _format_user_content(
        self, Question: str, Options: str, Model_Solution_Steps: list, **kwargs
    ) -> str:

        if isinstance(Model_Solution_Steps, str):
            Model_Solution_Steps = ast.literal_eval(Model_Solution_Steps)

        if Options:
            parsed_model_output_step = "\n".join(Model_Solution_Steps)
            # parsed_model_output_step = "\n".join(
            #     [step.replace(f"Step {i+1}: ", "") for i, step in enumerate(Model_Solution_Steps)]
            # )
            user_content_string = f"Question:\n{Question}\n\nOptions:\n{Options}\n\nModel Output:\n{parsed_model_output_step}"
        else:
            parsed_model_output_step = "\n".join(Model_Solution_Steps)
            user_content_string = (
                f"Question:\n{Question}\n\nModel Output:\n{parsed_model_output_step}"
            )

        return user_content_string

    def _format_assistant_content(
        self,
        Model_Solution_Error_Reason: str,
        Model_Solution_First_Error_Step: str,
        Model_Solution_Correctness: str,
        **kwargs,
    ) -> str:

        if isinstance(Model_Solution_Error_Reason, str):
            Model_Solution_Error_Reason = ast.literal_eval(Model_Solution_Error_Reason)
        Model_Solution_Error_Reason = [m.strip() for m in Model_Solution_Error_Reason]
        # Model_Solution_Error_Reason = "\n".join(Model_Solution_Error_Reason)
        Model_Solution_Error_Reason = Model_Solution_Error_Reason[0]

        if "incorrect" in Model_Solution_Correctness:
            assistant_content_string = f"Reasoning Correctness: {Model_Solution_Correctness}\n\nStep number: {Model_Solution_First_Error_Step}\n\nError Explanation:\n\n{Model_Solution_Error_Reason}"
        else:
            assistant_content_string = (
                f"Reasoning Correctness: {Model_Solution_Correctness}"
            )
        return assistant_content_string

    @override
    def format_dataset(self) -> Dataset:
        json_ds = []
        for line in self.ds:
            user_content = self._format_user_content(**line)
            assistant_content = self._format_assistant_content(**line)
            if self.prompt_obj["is_grpo"]:
                json_ds.append(
                    {
                        "prompt": [
                            {"role": "system", "content": self.prompt_obj["system_prompt"]},
                            {"role": "user", "content": user_content}
                        ],
                        "answer": assistant_content
                    }
                )
            else:
                json_ds.append(
                    {
                        "messages": [
                            {"role": "system", "content": self.prompt_obj["system_prompt"]},
                            {"role": "user", "content": user_content},
                            {"role": "assistant", "content": assistant_content},
                        ]
                    }
                )
        hf_ds = Dataset.from_list(json_ds).train_test_split(test_size=0.2, seed=42)
        return hf_ds


DATASET_TO_LOADER = {
    "Mr-GSM8K": MrGSM8KLoader, 
    "Mr-Ben": MrBenLoader,
    "gsm8k": GSM8KLoader
}
