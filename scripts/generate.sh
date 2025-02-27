#!bin/bash

python src/inference/generate.py \
    --model_path $1 \
    --prompt_file prompts/test.json \
    --output_dir outputs