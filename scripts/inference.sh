#!bin/bash


python src/inference/inference.py \
    --model_name $1 \
    --config_path config/inference/commonsenseqa_test.yaml \
    --device $2

python src/inference/inference.py \
    --model_name $1 \
    --config_path config/inference/commonsenseqa_train.yaml \
    --device $2

python src/inference/inference.py \
    --model_name $1 \
    --config_path config/inference/qasc_test.yaml \
    --device $2

python src/inference/inference.py \
    --model_name $1 \
    --config_path config/inference/qasc_train.yaml \
    --device $2   

python src/inference/inference.py \
    --model_name $1 \
    --config_path config/inference/strategyqa_test.yaml \
    --device $2

python src/inference/inference.py \
    --model_name $1 \
    --config_path config/inference/strategyqa_train.yaml \
    --device $2