#!/bin/bash

echo "CommonsenseQA Critic"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/commonsense_qa.tsv \
    --prediction_file api/benchmark/outputs/o1-mini/critic/output_batch_api_data_commonsense_qa_range_0_1136_model_o1-mini.jsonl

echo
    
echo "CommonsenseQA Judge"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/commonsense_qa.tsv \
    --prediction_file api/benchmark/outputs/o1-mini/judge/output_batch_api_data_commonsense_qa_range_0_1136_model_o1-mini.jsonl

echo

echo "CommonsenseQA Judge with guidelines"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/commonsense_qa.tsv \
    --prediction_file api/benchmark/outputs/o1-mini/judge_with_guidelines/output_batch_api_data_commonsense_qa_range_0_1136_model_o1-mini.jsonl

echo

echo "--------------------------------"

echo

echo "OpenBookQA Critic"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/openbookqa.tsv \
    --prediction_file api/benchmark/outputs/o1-mini/critic/output_batch_api_data_openbookqa_range_0_447_model_o1-mini.jsonl
    
echo

echo "OpenBookQA Judge"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/openbookqa.tsv \
    --prediction_file api/benchmark/outputs/o1-mini/judge/output_batch_api_data_openbookqa_range_0_447_model_o1-mini.jsonl

echo

echo "OpenBookQA Judge with guidelines"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/openbookqa.tsv \
    --prediction_file api/benchmark/outputs/o1-mini/judge_with_guidelines/output_batch_api_data_openbookqa_range_0_447_model_o1-mini.jsonl

echo

echo "--------------------------------"

echo

echo "QASC Critic"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/qasc.tsv \
    --prediction_file api/benchmark/outputs/o1-mini/critic/output_batch_api_data_qasc_range_0_509_model_o1-mini.jsonl
    
echo

echo "QASC Judge"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/qasc.tsv \
    --prediction_file api/benchmark/outputs/o1-mini/judge/output_batch_api_data_qasc_range_0_509_model_o1-mini.jsonl

echo

echo "QASC Judge with guidelines"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/qasc.tsv \
    --prediction_file api/benchmark/outputs/o1-mini/judge_with_guidelines/output_batch_api_data_qasc_range_0_509_model_o1-mini.jsonl

echo

echo "--------------------------------"

echo

echo "StrategyQA Critic"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/StrategyQA.tsv \
    --prediction_file api/benchmark/outputs/o1-mini/critic/output_batch_api_data_StrategyQA_range_0_683_model_o1-mini.jsonl
    
echo

echo "StrategyQA Judge"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/StrategyQA.tsv \
    --prediction_file api/benchmark/outputs/o1-mini/judge/output_batch_api_data_StrategyQA_range_0_683_model_o1-mini.jsonl

echo

echo "StrategyQA Judge with guidelines"
python api/human_model_accuracy.py \
    --benchmark_file data/benchmark/annotated/StrategyQA.tsv \
    --prediction_file api/benchmark/outputs/o1-mini/judge_with_guidelines/output_batch_api_data_StrategyQA_range_0_683_model_o1-mini.jsonl

echo