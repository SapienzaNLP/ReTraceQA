import os
import jsonlines
from argparse import ArgumentParser
from tqdm import tqdm
from xfinder.eval import Evaluator


def xfinder_setup(model_name="xFinder-llama38it"):
    # Initialize Evaluator object
    evaluator = Evaluator(
        model_name=model_name,
        inference_mode="local",  # Inference mode, 'local' or 'api'
        model_path_or_url=f"IAAR-Shanghai/{model_name}",  # Anonymized model path or URL
    )
    return evaluator


def xfinder_eval(
    input_dir: str,
    output_dir: str,
) -> None:


    xfinder_evaluator = xfinder_setup()

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for file in os.listdir(input_dir):
        if file.endswith(".jsonl"):
            with jsonlines.open(os.path.join(input_dir, file), "r") as in_f, \
                 jsonlines.open(os.path.join(output_dir, file), "w") as out_f:

                for sample in tqdm(in_f):
                    # annotate with xfinder

                    if sample['choices']:
                        answer_range = [[l, t] for l,t in zip(sample['choices']['label'], sample['choices']['text'])]
                        xfinder_question = f"{sample['question']} Answer Choices: {' '.join(f'({l}) {t}' for l, t in answer_range)}"
                        answer_type = "alphabet_option"
                        correct_answer = sample['answer']
                        model_output = sample['model_output']
                    else:
                        # answer_range = ["True", "False"]
                        # xfinder_question = f"{sample['question']} True or False?"
                        answer_range = ["yes", "no"]
                        xfinder_question = f"{sample['question']} yes or no?"

                        answer_type = "categorical_label"
                        correct_answer = "yes" if sample["answer"] is True else "no"
                        model_output = sample['model_output']

                    result = xfinder_evaluator.evaluate_single_item(
                        question=xfinder_question,
                        llm_output=model_output,
                        answer_range=answer_range,
                        answer_type=answer_type,
                        correct_answer=str(correct_answer),
                    )


                    xfinder_extracted_answer = result[-3]

                    xfinder_accuracy = result[-1]

                    output_sample = {**sample, "xfinder_extracted_answer": xfinder_extracted_answer, "xfinder_accuracy": xfinder_accuracy}

                    out_f.write(output_sample)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate reward model (decoder)")
    parser.add_argument("--input_dir", help="Path to the data to be evaluated with xFinder", type=str)
    parser.add_argument("--output_dir", help="Path for the output", type=str)
    args = parser.parse_args()
    xfinder_eval(**vars(args))