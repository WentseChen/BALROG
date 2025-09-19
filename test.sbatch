#!/bin/bash
#SBATCH --job-name=test
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=gpuA40x4
#SBATCH --account=bezc-delta-gpu
#SBATCH --time=23:59:59
#SBATCH --gpus-per-node=1


source /u/wchen11/anaconda3/bin/activate
conda activate zero

export HF_HOME=/projects/bezc
export TRANSFORMERS_CACHE=/projects/bezc
export HF_DATASETS_CACHE=/projects/bezc

HF_Token=YOUR_HF_TOKEN
huggingface-cli login --token $HF_Token
export HF_TOKEN=$HF_Token

# model_name=gpt-4o-mini
model_name=Qwen/Qwen2.5-3B-Instruct

CUDA_VISIBLE_DEVICES=0 vllm serve $model_name --port 8000 --tensor-parallel-size 1 --dtype bfloat16 & 

cd /u/wchen11/incontext_RL/collect
python waiting.py --model_name $model_name

cd /u/wchen11/BALROG
python eval.py \
    ++agent.type=cot \
    ++agent.max_image_history=0 \
    ++agent.max_text_history=1 \
    ++agent.max_cot_history=1 \
    client.client_name=vllm \
    client.model_id=$model_name \
    client.base_url=http://0.0.0.0:8000/v1 \
    eval.num_workers=32
