#!bin/bash

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --config_path config/inference/commonsenseqa_train.yaml \
    --device cuda:0

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --config_path config/inference/openbookqa_train.yaml \
    --device cuda:0

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --config_path config/inference/qasc_train.yaml \
    --device cuda:0

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --config_path config/inference/strategyqa_train.yaml \
    --device cuda:0



python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-3B-Instruct \
    --config_path config/inference/commonsenseqa_train.yaml \
    --device cuda:0

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-3B-Instruct \
    --config_path config/inference/openbookqa_train.yaml \
    --device cuda:0

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-3B-Instruct \
    --config_path config/inference/qasc_train.yaml \
    --device cuda:0

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-3B-Instruct \
    --config_path config/inference/strategyqa_train.yaml \
    --device cuda:0



python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-7B-Instruct \
    --config_path config/inference/commonsenseqa_train.yaml \
    --device cuda:0

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-7B-Instruct \
    --config_path config/inference/openbookqa_train.yaml \
    --device cuda:0

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-7B-Instruct \
    --config_path config/inference/qasc_train.yaml \
    --device cuda:0

python src/inference/inference.py \
    --model_name Qwen/Qwen2.5-7B-Instruct \
    --config_path config/inference/strategyqa_train.yaml \
    --device cuda:0