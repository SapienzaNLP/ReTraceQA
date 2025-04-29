#!/bin/bash

echo "CommonsenseQA Judge"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/commonsense_qa.tsv \
    --prediction_file api/benchmark/outputs/deepseek-reasoner/judge/output_commonsense_qa_model_deepseek-reasoner.jsonl

echo

echo "--------------------------------"

echo

echo "OpenBookQA Judge"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/openbookqa.tsv \
    --prediction_file api/benchmark/outputs/deepseek-reasoner/judge/output_openbookqa_model_deepseek-reasoner.jsonl

echo

echo "--------------------------------"

echo

echo "QASC Judge"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/qasc.tsv \
    --prediction_file api/benchmark/outputs/deepseek-reasoner/judge/output_qasc_model_deepseek-reasoner.jsonl

echo

echo "--------------------------------"

echo

echo "StrategyQA Judge"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/StrategyQA.tsv \
    --prediction_file api/benchmark/outputs/deepseek-reasoner/judge/output_StrategyQA_model_deepseek-reasoner.jsonl

echo