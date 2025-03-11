import json


def extract_prompt(prompt_file: str, prompt_id: int) -> dict:
    with open(prompt_file) as f:
        prompt = json.load(f)

    if isinstance(prompt, list): 
        prompt = [p for p in prompt if p["id"] == prompt_id][0]

    return prompt
