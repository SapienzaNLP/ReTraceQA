from abc import ABC, abstractmethod
from datasets import Dataset, load_dataset, concatenate_datasets
from typing_extensions import override


class PRMDatasetLoader(ABC):
    def __init__(
        self, 
        dataset_path: str, 
        dataset_name: str, 
        dataset_split: str, 
        system_prompt:str, 
        test_size: float = 0.1,
        seed: int = 42
    ) -> None:
        self.dataset_path = dataset_path
        self.dataset_name = dataset_name
        self.dataset_split = dataset_split
        self.system_prompt = system_prompt
        self.test_size = test_size
        self.seed = seed

    @abstractmethod
    def format_dataset(self):
        raise NotImplementedError


class PRMLoader(PRMDatasetLoader):
    def __init__(self, dataset_path, dataset_name, dataset_split, system_prompt, test_size, seed):
        super().__init__(dataset_path, dataset_name, dataset_split, system_prompt, test_size, seed)

        if self.dataset_name:
            self.ds = load_dataset(
                path=self.dataset_path, name=self.dataset_name, split=self.dataset_split
            )
        else:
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

        return Dataset.from_list(json_ds).train_test_split(self.test_size)
    

DATASET_TO_LOADER = {
    "commonsense-prm": PRMLoader,
}
