#!/bin/bash
#SBATCH --job-name=eval_baba
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=gpuA40x4
#SBATCH --account=bezc-delta-gpu
#SBATCH --time=24:00:00
#SBATCH --gpus-per-node=1

source /u/wchen11/anaconda3/bin/activate
conda activate balrog

HF_Token=YOUR_HF_TOKEN
huggingface-cli login --token $HF_Token
export HF_TOKEN=$HF_Token

cache_dir=/projects/bezc
export HF_HOME=$cache_dir
export HF_DATASETS_CACHE=$cache_dir
export TRANSFORMERS_CACHE=$cache_dir
export HF_METRICS_CACHE=$cache_dir

# model=meta-llama/Llama-3.2-3B-Instruct
# model=meta-llama/Llama-3.1-8B-Instruct
# model=Qwen/Qwen2.5-3B-Instruct
model=Qwen/Qwen2.5-7B-Instruct
vllm serve $model --port 8080 --tensor-parallel-size 1 --dtype bfloat16 &
sleep 15

cd /u/wchen11/BALROG
# pass model to train.sh
./train_crafter.sh $model