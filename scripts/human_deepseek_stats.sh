#!/bin/bash

echo "CommonsenseQA Critic"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/commonsense_qa.tsv \
    --prediction_file data/benchmark/models/outputs/deepseek-reasoner/critic/output_commonsense_qa_model_deepseek-reasoner.jsonl

echo

echo "CommonsenseQA Judge"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/commonsense_qa.tsv \
    --prediction_file data/benchmark/models/outputs/deepseek-reasoner/judge/output_commonsense_qa_model_deepseek-reasoner.jsonl

echo

echo "--------------------------------"

echo

echo "OpenBookQA Critic"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/openbookqa.tsv \
    --prediction_file data/benchmark/models/outputs/deepseek-reasoner/critic/output_openbookqa_model_deepseek-reasoner.jsonl

echo

echo "OpenBookQA Judge"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/openbookqa.tsv \
    --prediction_file data/benchmark/models/outputs/deepseek-reasoner/judge/output_openbookqa_model_deepseek-reasoner.jsonl

echo

echo "--------------------------------"

echo "QASC Critic"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/qasc.tsv \
    --prediction_file data/benchmark/models/outputs/deepseek-reasoner/critic/output_qasc_model_deepseek-reasoner.jsonl

echo

echo "QASC Judge"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/qasc.tsv \
    --prediction_file data/benchmark/models/outputs/deepseek-reasoner/judge/output_qasc_model_deepseek-reasoner.jsonl

echo

echo "--------------------------------"

echo "StrategyQA Critic"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/StrategyQA.tsv \
    --prediction_file data/benchmark/models/outputs/deepseek-reasoner/critic/output_StrategyQA_model_deepseek-reasoner.jsonl

echo

echo "StrategyQA Judge"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/StrategyQA.tsv \
    --prediction_file data/benchmark/models/outputs/deepseek-reasoner/judge/output_StrategyQA_model_deepseek-reasoner.jsonl

echo