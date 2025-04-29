#!/bin/bash

python src/evaluation/xfinder_eval.py \
    --input_dir inference_nosteps/commonsense_qa/validation \
    --output_dir evaluation_nosteps/commonsense_qa/validation

python src/evaluation/xfinder_eval.py \
    --input_dir inference_nosteps/qasc/validation \
    --output_dir evaluation_nosteps/qasc/validation

# python src/evaluation/xfinder_eval.py \
#     --input_dir inference_nosteps/StrategyQA/test \
#     --output_dir evaluation_nosteps/StrategyQA/test