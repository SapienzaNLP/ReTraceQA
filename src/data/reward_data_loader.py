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


class DatasetLoaderReward(ABC):
    def __init__(
        self, dataset_path: str, dataset_name: str, dataset_split: str, seed: int, test_size: float, system_prompt: str = None
    ) -> None:
        self.dataset_path = dataset_path
        self.dataset_name = dataset_name
        self.dataset_split = dataset_split
        self.seed = seed
        self.test_size = test_size
        self.system_prompt = system_prompt
        self.ds = load_dataset(
            path=self.dataset_path, name=self.dataset_name, split=self.dataset_split
        )

    @abstractmethod
    def format_dataset(self):
        raise NotImplementedError


class MrGSM8KLoaderDec(DatasetLoaderReward):
    def __init__(self, dataset_path, dataset_name, dataset_split, seed, test_size, system_prompt):
        super().__init__(dataset_path, dataset_name, dataset_split, seed, test_size, system_prompt)

    def _format_user_content(
        self, 
        concatenated_text: tuple, 
        strategy: str
    ) -> str:
        
        user_content_string = None

        if "standard" in strategy:
            question, steps = concatenated_text
            user_content_string = (
                f"Question:\n{question}\n\nReasoning Steps:\n{"\n".join(steps)}"
            )

        elif "step_pairs" in strategy:
            question = concatenated_text[0]
            first_step = concatenated_text[1]
            second_step = None

            if len(concatenated_text) == 3:
                second_step = concatenated_text[2]
                
            user_content_string = (
                f"Question:\n{question}\n\nReasoning Steps:\n{first_step}\n{second_step}" if second_step else f"Question:\n{question}\n\nReasoning Steps:\n{first_step}"
            )

        return user_content_string

    def _format_assistant_content(
        self,
        label: int,
    ) -> str:
        
        label_string = "correct" if label else "wrong"
        assistant_content_string = f"Reasoning Correctness: {label_string}"
        return assistant_content_string

    @override
    def format_dataset(self, strategy: str = "standard", sampling: str = None) -> Dataset:
        concatenated_texts = []
        labels = []
        for question, solution_correctness, steps, first_error_step in zip(
            self.ds["question"], 
            self.ds["model_output_solution_correctness"],
            self.ds["model_output_steps"],
            self.ds["model_output_solution_first_error_step"]
        ):
            steps = ast.literal_eval(steps)

            # Learning the reasoning correctness from the whole input.
            if "standard" in strategy:
                concatenated_texts.append((question, steps))
                labels.append(1) if "correct" in solution_correctness else labels.append(0)

            # Learning the reasoning correctnes from pairs of steps.
            elif "step_pairs" in strategy:
                if "correct" in solution_correctness:
                    for i in range(len(steps) - 1):
                        concatenated_texts.append((question,  steps[i], steps[i + 1]))
                        labels.append(1)
                elif "wrong" in solution_correctness:
                    first_error_step = int(first_error_step)
                    if first_error_step == 1:
                        concatenated_texts.append((question, steps[0]))
                        labels.append(0)
                    else:
                        for i in range(first_error_step - 1):
                            concatenated_texts.append((question,  steps[i], steps[i + 1]))
                            labels.append(0) if i == first_error_step - 2 else labels.append(1)

        if sampling is not None:
            if "oversampling" in sampling:
                # Perform random oversampling of the instances with labels=0
                positive_indices = [i for i, label in enumerate(labels) if label == 1]
                negative_indices = [i for i, label in enumerate(labels) if label == 0]

                # Determine the number of samples to match
                num_positive_samples = len(positive_indices)
                num_negative_samples = len(negative_indices)

                # Oversample negative samples to match the number of positive samples
                if num_negative_samples < num_positive_samples:
                    oversampled_negative_indices = random.choices(negative_indices, k=num_positive_samples - num_negative_samples)
                    negative_indices.extend(oversampled_negative_indices)

                # Combine the indices and sort them
                selected_indices = sorted(positive_indices + negative_indices)

                # Filter concatenated_texts and labels based on selected indices
                concatenated_texts = [concatenated_texts[i] for i in selected_indices]
                labels = [labels[i] for i in selected_indices]
        
            elif "downsampling" in sampling:
                # Perform random undersampling of the instances with labels=1
                positive_indices = [i for i, label in enumerate(labels) if label == 1]
                negative_indices = [i for i, label in enumerate(labels) if label == 0]

                # Determine the number of samples to match
                num_positive_samples = len(positive_indices)
                num_negative_samples = len(negative_indices)

                # Undersample positive samples to match the number of negative samples
                if num_positive_samples > num_negative_samples:
                    undersampled_positive_indices = random.sample(positive_indices, num_negative_samples)
                    positive_indices = undersampled_positive_indices

                # Combine the indices and sort them
                selected_indices = sorted(positive_indices + negative_indices)

                # Filter concatenated_texts and labels based on selected indices
                concatenated_texts = [concatenated_texts[i] for i in selected_indices]
                labels = [labels[i] for i in selected_indices]

        json_ds = []
        for concatenated_text, label in zip(concatenated_texts, labels):
            user_content = self._format_user_content(concatenated_text, strategy=strategy)
            assistant_content = self._format_assistant_content(label)
            json_ds.append(
                {
                    "messages": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": assistant_content},
                    ]
                }
            )
        hf_ds = Dataset.from_list(json_ds).train_test_split(test_size=self.test_size, seed=self.seed)
        return hf_ds
    

class MrBenLoaderDec(DatasetLoaderReward):
    def __init__(self, dataset_path, dataset_name, dataset_split, seed, test_size, system_prompt):
        super().__init__(dataset_path, dataset_name, dataset_split, seed, test_size, system_prompt)

    def _format_user_content(
        self, 
        concatenated_text: tuple,
        strategy: str
    ) -> str:
        
        user_content_string = None

        if "standard" in strategy:
            question, options, steps = concatenated_text
            user_content_string = (
                f"Question:\n{question}\n\nOptions:\n{options}\n\nReasoning Steps:\n{"\n".join(steps)}"
            )

        elif "step_pairs" in strategy:
            question = concatenated_text[0]
            options = concatenated_text[1]
            first_step = concatenated_text[2]
            second_step = None

            if len(concatenated_text) == 4:
                second_step = concatenated_text[3]
            
            if options:
                user_content_string = (
                    f"Question:\n{question}\n\nOptions:\n{options}\n\nReasoning Steps:\n{first_step}\n{second_step}" if second_step else f"Question:\n{question}\n\nOptions:\n{options}\n\nReasoning Steps:\n{first_step}"
                )
            else:
                user_content_string = (
                    f"Question:\n{question}\n\nReasoning Steps:\n{first_step}\n{second_step}" if second_step else f"Question:\n{question}\n\nReasoning Steps:\n{first_step}"
                )

        return user_content_string
    

    def _format_assistant_content(
        self,
        label: int,
    ) -> str:
        
        label_string = "correct" if label else "incorrect"
        assistant_content_string = f"Reasoning Correctness: {label_string}"
        return assistant_content_string


    @override
    def format_dataset(self, strategy: str = "standard", sampling: str = None) -> Dataset:        
        concatenated_texts = []
        labels = []
        ground_truths = []
        for question, options, solution_correctness, steps, first_error_step, ground_truth_answer in zip(
            self.ds["Question"],
            self.ds["Options"],
            self.ds["Model_Solution_Correctness"],
            self.ds["Model_Solution_Steps"],
            self.ds["Model_Solution_First_Error_Step"],
            self.ds["Ground_Truth_Answer"]
        ):
            # Learning the reasoning correctness from the whole input.
            if "standard" in strategy:
                concatenated_texts.append((question, options, steps))
                labels.append(1) if "correct" == solution_correctness else labels.append(0)

            # Learning the reasoning correctnes from pairs of steps.
            elif "step_pairs" in strategy:
                if "correct" == solution_correctness:
                    for i in range(len(steps) - 1):
                        concatenated_texts.append((question,  options, steps[i], steps[i + 1]))
                        labels.append(1)
                elif "incorrect" == solution_correctness:
                    first_error_step = int(first_error_step)
                    if first_error_step == 1:
                        concatenated_texts.append((question, options, steps[0]))
                        labels.append(0)
                    else:
                        for i in range(first_error_step - 1):
                            concatenated_texts.append((question, options, steps[i], steps[i + 1]))
                            labels.append(0) if i == first_error_step - 2 else labels.append(1)

            ground_truths.append(ground_truth_answer)

        if sampling is not None:
            if "oversampling" in sampling:
                # Perform random oversampling of the instances with labels=0
                positive_indices = [i for i, label in enumerate(labels) if label == 1]
                negative_indices = [i for i, label in enumerate(labels) if label == 0]

                # Determine the number of samples to match
                num_positive_samples = len(positive_indices)
                num_negative_samples = len(negative_indices)

                # Oversample negative samples to match the number of positive samples
                if num_negative_samples < num_positive_samples:
                    oversampled_negative_indices = random.choices(negative_indices, k=num_positive_samples - num_negative_samples)
                    negative_indices.extend(oversampled_negative_indices)

                # Combine the indices and sort them
                selected_indices = sorted(positive_indices + negative_indices)

                # Filter concatenated_texts and labels based on selected indices
                concatenated_texts = [concatenated_texts[i] for i in selected_indices]
                labels = [labels[i] for i in selected_indices]
                ground_truths = [ground_truths[i] for i in selected_indices]
        
            elif "downsampling" in sampling:
                # Perform random undersampling of the instances with labels=1
                positive_indices = [i for i, label in enumerate(labels) if label == 1]
                negative_indices = [i for i, label in enumerate(labels) if label == 0]

                # Determine the number of samples to match
                num_positive_samples = len(positive_indices)
                num_negative_samples = len(negative_indices)

                # Undersample positive samples to match the number of negative samples
                if num_positive_samples > num_negative_samples:
                    undersampled_positive_indices = random.sample(positive_indices, num_negative_samples)
                    positive_indices = undersampled_positive_indices

                # Combine the indices and sort them
                selected_indices = sorted(positive_indices + negative_indices)

                # Filter concatenated_texts and labels based on selected indices
                concatenated_texts = [concatenated_texts[i] for i in selected_indices]
                labels = [labels[i] for i in selected_indices]
                ground_truths = [ground_truths[i] for i in selected_indices]

        json_ds = []
        for concatenated_text, label, ground_truth in zip(concatenated_texts, labels, ground_truths):
            user_content = self._format_user_content(concatenated_text, strategy=strategy)
            assistant_content = self._format_assistant_content(label)
            json_ds.append(
                {
                    "messages": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": assistant_content},
                    ],
                    "additional_data": {
                        "ground_truth_label": ground_truth
                    }
                }
            )
        hf_ds = Dataset.from_list(json_ds).train_test_split(test_size=self.test_size, seed=self.seed)
        return hf_ds


class MrGSM8KLoaderEnc(DatasetLoaderReward):
    def __init__(self, dataset_path, dataset_name, dataset_split, seed, test_size):
        super().__init__(dataset_path, dataset_name, dataset_split, seed, test_size)

    @override
    def format_dataset(self, strategy: str = "standard", sampling:str = None) -> Dataset:
        concatenated_texts = []
        labels = []
        for question, solution_correctness, steps, first_error_step in zip(
            self.ds["question"], 
            self.ds["model_output_solution_correctness"],
            self.ds["model_output_steps"],
            self.ds["model_output_solution_first_error_step"]
        ):
            
            steps = ast.literal_eval(steps)

            # Learning the reasoning correctness from the whole input.
            if "standard" in strategy:
                concatenated_texts.append(f'Question: {question} [SEP] {' [SEP] '.join(steps)}')
                labels.append(1) if "correct" in solution_correctness else labels.append(0)
            
            # Learning the reasoning correctnes from pairs of steps.
            elif "step_pairs" in strategy:
                if "correct" in solution_correctness:
                    for i in range(len(steps) - 1):
                        concatenated_texts.append(f'Question: {question} [SEP] {steps[i]} [SEP] {steps[i + 1]}')
                        labels.append(1)
                elif "wrong" in solution_correctness:
                    first_error_step = int(first_error_step)
                    if first_error_step == 1:
                        concatenated_texts.append(f'Question: {question} [SEP] {steps[0]}')
                        labels.append(0)
                    else:
                        for i in range(first_error_step - 1):
                            concatenated_texts.append(f'Question: {question} [SEP] {steps[i]} [SEP] {steps[i + 1]}')
                            labels.append(0) if i == first_error_step - 2 else labels.append(1)

        if sampling is not None:
            if "oversampling" in sampling:
                # Perform random oversampling of the instances with labels=0
                positive_indices = [i for i, label in enumerate(labels) if label == 1]
                negative_indices = [i for i, label in enumerate(labels) if label == 0]

                # Determine the number of samples to match
                num_positive_samples = len(positive_indices)
                num_negative_samples = len(negative_indices)

                # Oversample negative samples to match the number of positive samples
                if num_negative_samples < num_positive_samples:
                    oversampled_negative_indices = random.choices(negative_indices, k=num_positive_samples - num_negative_samples)
                    negative_indices.extend(oversampled_negative_indices)

                # Combine the indices and sort them
                selected_indices = sorted(positive_indices + negative_indices)

                # Filter concatenated_texts and labels based on selected indices
                concatenated_texts = [concatenated_texts[i] for i in selected_indices]
                labels = [labels[i] for i in selected_indices]
        
            elif "downsampling" in sampling:
                # Perform random undersampling of the instances with labels=1
                positive_indices = [i for i, label in enumerate(labels) if label == 1]
                negative_indices = [i for i, label in enumerate(labels) if label == 0]

                # Determine the number of samples to match
                num_positive_samples = len(positive_indices)
                num_negative_samples = len(negative_indices)

                # Undersample positive samples to match the number of negative samples
                if num_positive_samples > num_negative_samples:
                    undersampled_positive_indices = random.sample(positive_indices, num_negative_samples)
                    positive_indices = undersampled_positive_indices

                # Combine the indices and sort them
                selected_indices = sorted(positive_indices + negative_indices)

                # Filter concatenated_texts and labels based on selected indices
                concatenated_texts = [concatenated_texts[i] for i in selected_indices]
                labels = [labels[i] for i in selected_indices]

        hf_ds = Dataset.from_list([{"text": t, "label": l} for t, l in zip(concatenated_texts, labels)]).train_test_split(test_size=self.test_size, seed=self.seed)
        # hf_ds = Dataset.from_dict({"text": concatenated_texts, "label": labels}).train_test_split(test_size=self.test_size, seed=self.seed)
        return hf_ds


class MrBenLoaderEnc(DatasetLoaderReward):
    def __init__(self, dataset_path, dataset_name, dataset_split, seed, test_size):
        super().__init__(dataset_path, dataset_name, dataset_split, seed, test_size)

    @override
    def format_dataset(self, strategy: str = "standard", sampling:str = None) -> Dataset:
        concatenated_texts = []
        labels = []
        for question, options, solution_correctness, steps, first_error_step in zip(
            self.ds["Question"],
            self.ds["Options"],
            self.ds["Model_Solution_Correctness"],
            self.ds["Model_Solution_Steps"],
            self.ds["Model_Solution_First_Error_Step"]
        ):
            
            # Learning the reasoning correctness from the whole input.
            if "standard" in strategy:
                concatenated_texts.append(f'Question: {question} Options: {options} [SEP] {' [SEP] '.join(steps)}')
                labels.append(1) if "correct" == solution_correctness else labels.append(0)

            elif "step_pairs" in strategy:
                if "correct" == solution_correctness:
                    for i in range(len(steps) - 1):
                        if options:
                            concatenated_texts.append(f'Question: {question} Options: {options} [SEP] {steps[i]} [SEP] {steps[i + 1]}')
                        else:
                            concatenated_texts.append(f'Question: {question} [SEP] {steps[i]} [SEP] {steps[i + 1]}')
                        labels.append(1)
                elif "incorrect" == solution_correctness:
                    first_error_step = int(first_error_step)
                    if first_error_step == 1:
                        if options:
                            concatenated_texts.append(f'Question: {question} Options: {options} [SEP] {steps[0]}')
                        else:
                            concatenated_texts.append(f'Question: {question} [SEP] {steps[0]}')
                        labels.append(0)
                    else:
                        for i in range(first_error_step - 1):
                            if options:
                                concatenated_texts.append(f'Question: {question} Options: {options} [SEP] {steps[i]} [SEP] {steps[i + 1]}')
                            else:
                                concatenated_texts.append(f'Question: {question} [SEP] {steps[i]} [SEP] {steps[i + 1]}')
                            labels.append(0) if i == first_error_step - 2 else labels.append(1)

        if sampling is not None:
            if "oversampling" in sampling:
                # Perform random oversampling of the instances with labels=0
                positive_indices = [i for i, label in enumerate(labels) if label == 1]
                negative_indices = [i for i, label in enumerate(labels) if label == 0]

                # Determine the number of samples to match
                num_positive_samples = len(positive_indices)
                num_negative_samples = len(negative_indices)

                # Oversample negative samples to match the number of positive samples
                if num_negative_samples < num_positive_samples:
                    oversampled_negative_indices = random.choices(negative_indices, k=num_positive_samples - num_negative_samples)
                    negative_indices.extend(oversampled_negative_indices)

                # Combine the indices and sort them
                selected_indices = sorted(positive_indices + negative_indices)

                # Filter concatenated_texts and labels based on selected indices
                concatenated_texts = [concatenated_texts[i] for i in selected_indices]
                labels = [labels[i] for i in selected_indices]
        
            elif "downsampling" in sampling:
                # Perform random undersampling of the instances with labels=1
                positive_indices = [i for i, label in enumerate(labels) if label == 1]
                negative_indices = [i for i, label in enumerate(labels) if label == 0]

                # Determine the number of samples to match
                num_positive_samples = len(positive_indices)
                num_negative_samples = len(negative_indices)

                # Undersample positive samples to match the number of negative samples
                if num_positive_samples > num_negative_samples:
                    undersampled_positive_indices = random.sample(positive_indices, num_negative_samples)
                    positive_indices = undersampled_positive_indices

                # Combine the indices and sort them
                selected_indices = sorted(positive_indices + negative_indices)

                # Filter concatenated_texts and labels based on selected indices
                concatenated_texts = [concatenated_texts[i] for i in selected_indices]
                labels = [labels[i] for i in selected_indices]

        hf_ds = Dataset.from_list([{"text": t, "label": l} for t, l in zip(concatenated_texts, labels)]).train_test_split(test_size=self.test_size, seed=self.seed)
        # hf_ds = Dataset.from_dict({"text": concatenated_texts, "label": labels}).train_test_split(test_size=self.test_size, seed=self.seed)
        return hf_ds


DATASET_TO_LOADER = {
    "Mr-GSM8K-dec": MrGSM8KLoaderDec,
    "Mr-GSM8K-enc": MrGSM8KLoaderEnc,
    "Mr-Ben-dec": MrBenLoaderDec,
    "Mr-Ben-enc": MrBenLoaderEnc
}
