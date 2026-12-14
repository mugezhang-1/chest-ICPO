#!/bin/bash
#SBATCH --job-name=qwen35-grpo-sft_img_only_thinking_budget_1024_unfiltered_2000samples
#SBATCH --partition=quad
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --account PAS3526
#SBATCH --output=logs/qwen35-grpo-sft_img_only_thinking_budget_1024_unfiltered_2000samples.out

set -euo pipefail

# NVIDIA-only environment: remove ROCm visibility variables
unset ROCR_VISIBLE_DEVICES
unset HIP_VISIBLE_DEVICES

# ============================================================
# Chest-ICPO: Qwen3.5-9B + LoRA-SFT + Vanilla GRPO
# ============================================================

PROJECT_ROOT=/users/PAS2912/yusenpeng/chest-ICPO
VERL_ROOT=/fs/scratch/PAS3526/ICPO_5539/verl

# Environment
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/fs/scratch/PAS3526/ICPO_5539/uv_cache
export HF_HOME=/fs/scratch/PAS3526/ICPO_5539/hf_cache
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1

export OMP_NUM_THREADS=4
export NGPUS=1

# SFT checkpoint
export SFT_ADAPTER=/fs/scratch/PAS3526/advikaa/output/qwen_vqa_lora_with_answer_correct_only_img_1000/v0-20261125-165214/last-checkpoint

# Dataset
#export TRAIN_FILE=/fs/scratch/PAS3526/ICPO_5539/RL_dataset/prepared_with_answer_correct_only_img_NEW_PROMPT.parquet
#export VAL_FILE=/fs/scratch/PAS3526/ICPO_5539/RL_dataset/prepared_without_answer_correct_only_img_VALIDATION_NEW_PROMPT.parquet
export TRAIN_FILE=/fs/scratch/PAS3526/ICPO_5539/RL_dataset/train_balanced_2000_seed42.parquet
export VAL_FILE=/fs/scratch/PAS3526/ICPO_5539/RL_dataset/val_balanced_200_seed42.parquet


mkdir -p "$HF_HOME"

cd "$PROJECT_ROOT"

# GPU diagnostics
echo "===== SLURM JOB ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPUs:"
nvidia-smi

echo "===== GPU ENVIRONMENT ====="
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-unset}"
echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-unset}"

echo "===== SFT CHECKPOINT ====="
echo "SFT adapter: $SFT_ADAPTER"
cat "$SFT_ADAPTER/adapter_config.json"

echo "===== STARTING GRPO FROM SFT ====="

# Reduce informational logs
export VLLM_LOGGING_LEVEL=ERROR
export TRANSFORMERS_VERBOSITY=error
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false

# Reduce Ray startup/logging noise
export RAY_COLOR_PREFIX=0
export RAY_DEDUP_LOGS=1

# Suppress Python UserWarning/FutureWarning messages
export PYTHONWARNINGS="ignore::FutureWarning,ignore::UserWarning"

bash scripts/rl/train_grpo_sft.sh

echo "===== GRPO FINISHED ====="
