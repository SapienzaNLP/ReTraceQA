#!/bin/bash

echo "CommonsenseQA Critic"
python src/benchmark/human_model_stats.py \
    --data_split commonseseqa \
    --prediction_file data/benchmark/models/outputs/o1-mini/critic/output_batch_api_data_commonsense_qa_range_0_1136_model_o1-mini.jsonl

echo
    
echo "CommonsenseQA Judge"
python src/benchmark/human_model_stats.py \
    --data_split commonseseqa \
    --prediction_file data/benchmark/models/outputs/o1-mini/judge/output_batch_api_data_commonsense_qa_range_0_1136_model_o1-mini.jsonl

echo

echo "CommonsenseQA Judge with guidelines"
python src/benchmark/human_model_stats.py \
    --data_split commonseseqa \
    --prediction_file data/benchmark/models/outputs/o1-mini/judge_with_guidelines/output_batch_api_data_commonsense_qa_range_0_1136_model_o1-mini.jsonl

echo

echo "--------------------------------"

echo

echo "OpenBookQA Critic"
python src/benchmark/human_model_stats.py \
    --data_split openbookqa \
    --prediction_file data/benchmark/models/outputs/o1-mini/critic/output_batch_api_data_openbookqa_range_0_447_model_o1-mini.jsonl
    
echo

echo "OpenBookQA Judge"
python src/benchmark/human_model_stats.py \
    --data_split openbookqa \
    --prediction_file data/benchmark/models/outputs/o1-mini/judge/output_batch_api_data_openbookqa_range_0_447_model_o1-mini.jsonl

echo

echo "OpenBookQA Judge with guidelines"
python src/benchmark/human_model_stats.py \
    --data_split openbookqa \
    --prediction_file data/benchmark/models/outputs/o1-mini/judge_with_guidelines/output_batch_api_data_openbookqa_range_0_447_model_o1-mini.jsonl

echo

echo "--------------------------------"

echo

echo "QASC Critic"
python src/benchmark/human_model_stats.py \
    --data_spli qasc \
    --prediction_file data/benchmark/models/outputs/o1-mini/critic/output_batch_api_data_qasc_range_0_509_model_o1-mini.jsonl
    
echo

echo "QASC Judge"
python src/benchmark/human_model_stats.py \
    --data_spli qasc \
    --prediction_file data/benchmark/models/outputs/o1-mini/judge/output_batch_api_data_qasc_range_0_509_model_o1-mini.jsonl

echo

echo "QASC Judge with guidelines"
python src/benchmark/human_model_stats.py \
    --data_spli qasc \
    --prediction_file data/benchmark/models/outputs/o1-mini/judge_with_guidelines/output_batch_api_data_qasc_range_0_509_model_o1-mini.jsonl

echo

echo "--------------------------------"

echo

echo "StrategyQA Critic"
python src/benchmark/human_model_stats.py \
    --data_split strategyqa \
    --prediction_file data/benchmark/models/outputs/o1-mini/critic/output_batch_api_data_StrategyQA_range_0_683_model_o1-mini.jsonl
    
echo

echo "StrategyQA Judge"
python src/benchmark/human_model_stats.py \
    --data_split strategyqa \
    --prediction_file data/benchmark/models/outputs/o1-mini/judge/output_batch_api_data_StrategyQA_range_0_683_model_o1-mini.jsonl

echo

echo "StrategyQA Judge with guidelines"
python src/benchmark/human_model_stats.py \
    --data_split strategyqa \
    --prediction_file data/benchmark/models/outputs/o1-mini/judge_with_guidelines/output_batch_api_data_StrategyQA_range_0_683_model_o1-mini.jsonl

echo