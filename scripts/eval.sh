#!/bin/bash

python src/evaluation/reward_model_decoder_eval.py \
    --ckpt_path Qwen/Qwen2.5-0.5B-Instruct \
    --config_path config/eval/reward/decoder/reward_model_decoder.yaml

python src/evaluation/reward_model_decoder_eval.py \
    --ckpt_path Qwen/Qwen2.5-1.5B-Instruct \
    --config_path config/eval/reward/decoder/reward_model_decoder.yaml

python src/evaluation/reward_model_decoder_eval.py \
    --ckpt_path Qwen/Qwen2.5-7B-Instruct \
    --config_path config/eval/reward/decoder/reward_model_decoder.yaml

python src/evaluation/reward_model_decoder_eval.py \
    --ckpt_path meta-llama/Llama-3.2-1B-Instruct \
    --config_path config/eval/reward/decoder/reward_model_decoder.yaml

python src/evaluation/reward_model_decoder_eval.py \
    --ckpt_path meta-llama/Llama-3.2-3B-Instruct \
    --config_path config/eval/reward/decoder/reward_model_decoder.yaml

python src/evaluation/reward_model_decoder_eval.py \
    --ckpt_path meta-llama/Llama-3.1-8B-Instruct \
    --config_path config/eval/reward/decoder/reward_model_decoder.yaml

python src/evaluation/reward_model_decoder_eval.py \
    --ckpt_path microsoft/Phi-4-mini-instruct \
    --config_path config/eval/reward/decoder/reward_model_decoder.yaml

python src/evaluation/reward_model_decoder_eval.py \
    --ckpt_path deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --config_path config/eval/reward/decoder/reward_model_decoder.yaml