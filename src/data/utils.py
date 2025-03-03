import json

def extract_prompt(prompt_path: str) -> dict:
    with open(prompt_path) as f:
        prompt = json.load(f)
    return prompt