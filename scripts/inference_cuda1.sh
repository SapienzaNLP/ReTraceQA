#!bin/bash

python src/inference/inference.py \
    --model_name meta-llama/Llama-3.2-1B-Instruct \
    --config_path config/inference/commonsenseqa_train.yaml \
    --device cuda:1

python src/inference/inference.py \
    --model_name meta-llama/Llama-3.2-1B-Instruct \
    --config_path config/inference/openbookqa_train.yaml \
    --device cuda:1

python src/inference/inference.py \
    --model_name meta-llama/Llama-3.2-1B-Instruct \
    --config_path config/inference/qasc_train.yaml \
    --device cuda:1

python src/inference/inference.py \
    --model_name meta-llama/Llama-3.2-1B-Instruct \
    --config_path config/inference/strategyqa_train.yaml \
    --device cuda:1



python src/inference/inference.py \
    --model_name meta-llama/Llama-3.2-3B-Instruct \
    --config_path config/inference/commonsenseqa_train.yaml \
    --device cuda:1

python src/inference/inference.py \
    --model_name meta-llama/Llama-3.2-3B-Instruct \
    --config_path config/inference/openbookqa_train.yaml \
    --device cuda:1

python src/inference/inference.py \
    --model_name meta-llama/Llama-3.2-3B-Instruct \
    --config_path config/inference/qasc_train.yaml \
    --device cuda:1

python src/inference/inference.py \
    --model_name meta-llama/Llama-3.2-3B-Instruct \
    --config_path config/inference/strategyqa_train.yaml \
    --device cuda:1



python src/inference/inference.py \
    --model_name microsoft/Phi-4-mini-instruct \
    --config_path config/inference/commonsenseqa_train.yaml \
    --device cuda:1

python src/inference/inference.py \
    --model_name microsoft/Phi-4-mini-instruct \
    --config_path config/inference/openbookqa_train.yaml \
    --device cuda:1

python src/inference/inference.py \
    --model_name microsoft/Phi-4-mini-instruct \
    --config_path config/inference/qasc_train.yaml \
    --device cuda:1

python src/inference/inference.py \
    --model_name microsoft/Phi-4-mini-instruct \
    --config_path config/inference/strategyqa_train.yaml \
    --device cuda:1



python src/inference/inference.py \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --config_path config/inference/commonsenseqa_train.yaml \
    --device cuda:1

python src/inference/inference.py \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --config_path config/inference/openbookqa_train.yaml \
    --device cuda:1

python src/inference/inference.py \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --config_path config/inference/qasc_train.yaml \
    --device cuda:1

python src/inference/inference.py \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --config_path config/inference/strategyqa_train.yaml \
    --device cuda:1