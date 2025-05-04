#!bin/bash

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --config_path config/inference/ARC-Challenge_test.yaml \
    --device cuda:0

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-3B-Instruct \
    --config_path config/inference/ARC-Challenge_test.yaml \
    --device cuda:0

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-7B-Instruct \
    --config_path config/inference/ARC-Challenge_test.yaml \
    --device cuda:0