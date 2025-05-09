#!bin/bash

python src/evaluation/majority_voting.py \
    --input_dir evaluation/commonsense_qa/validation \
    --output_dir evaluation/commonsense_qa/validation/stats

python src/evaluation/majority_voting.py \
    --input_dir evaluation/openbookqa/test \
    --output_dir evaluation/openbookqa/test/stats

python src/evaluation/majority_voting.py \
    --input_dir evaluation/qasc/validation \
    --output_dir evaluation/qasc/validation/stats

python src/evaluation/majority_voting.py \
    --input_dir evaluation/StrategyQA/test \
    --output_dir evaluation/StrategyQA/test/stats