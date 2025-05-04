#!/bin/bash

echo "CommonsenseQA Critic"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/commonsense_qa.tsv \
    --prediction_file data/benchmark/models/outputs/gpt-4o-mini/critic/output_batch_api_data_commonsense_qa_range_0_1136_model_gpt-4o-mini.jsonl

echo
    
echo "CommonsenseQA Judge"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/commonsense_qa.tsv \
    --prediction_file data/benchmark/models/outputs/gpt-4o-mini/judge/output_batch_api_data_commonsense_qa_range_0_1136_model_gpt-4o-mini.jsonl

echo

echo "--------------------------------"

echo

echo "OpenBookQA Critic"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/openbookqa.tsv \
    --prediction_file data/benchmark/models/outputs/gpt-4o-mini/critic/output_batch_api_data_openbookqa_range_0_447_model_gpt-4o-mini.jsonl
    
echo

echo "OpenBookQA Judge"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/openbookqa.tsv \
    --prediction_file data/benchmark/models/outputs/gpt-4o-mini/judge/output_batch_api_data_openbookqa_range_0_447_model_gpt-4o-mini.jsonl

echo

echo "--------------------------------"

echo

echo "QASC Critic"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/qasc.tsv \
    --prediction_file data/benchmark/models/outputs/gpt-4o-mini/critic/output_batch_api_data_qasc_range_0_509_model_gpt-4o-mini.jsonl
    
echo

echo "QASC Judge"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/qasc.tsv \
    --prediction_file data/benchmark/models/outputs/gpt-4o-mini/judge/output_batch_api_data_qasc_range_0_509_model_gpt-4o-mini.jsonl

echo

echo "--------------------------------"

echo

echo "StrategyQA Critic"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/StrategyQA.tsv \
    --prediction_file data/benchmark/models/outputs/gpt-4o-mini/critic/output_batch_api_data_StrategyQA_range_0_683_model_gpt-4o-mini.jsonl
    
echo

echo "StrategyQA Judge"
python src/benchmark/human_model_stats.py \
    --benchmark_file data/benchmark/annotated/StrategyQA.tsv \
    --prediction_file data/benchmark/models/outputs/gpt-4o-mini/judge/output_batch_api_data_StrategyQA_range_0_683_model_gpt-4o-mini.jsonl

echo