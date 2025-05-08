#!/bin/bash
#SBATCH --job-name=llm_as_a_judge                   # Job name
#SBATCH -o /leonardo/home/userexternal/fmolfese/llm-reasoning-verifier/logs/llm_as_a_judge.out       # Name of stdout output file
#SBATCH -e /leonardo/home/userexternal/fmolfese/llm-reasoning-verifier/logs/llm_as_a_judge.err     # Name of stderr error file

#SBATCH -A IscrC_NCKB
#SBATCH -p boost_usr_prod
#SBATCH --time 24:00:00  
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --exclusive

cd /leonardo/home/userexternal/fmolfese/llm-reasoning-verifier
source .env/bin/activate
module load cuda/12.1
export HF_HOME=$SCRATCH/hf_cache

python src/inference/llm_as_a_judge.py \
    --model_name "Qwen/Qwen2.5-72B-Instruct" \
    --config_path "config/inference/llm_as_a_judge.yaml"