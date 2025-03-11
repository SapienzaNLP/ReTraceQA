#!/bin/bash

python src/evaluation/eval.py \
    --model_name "deepseek-ai/DeepSeek-R1-Distill-Llama-8B" \
    --adapter_path "runs/mr-gsm8k/grpo/DeepSeek-R1-Distill-Llama-8B/checkpoint-500" \
    --prompt_path "prompts/eval.json" \
    --prompt_id "2" \
    --dataset_path "Randolphzeng/Mr-GSM8K" \
    --dataset_name "" \
    --dataset_split "test" \
    --output_dir "evaluation"