'''
Reasoning-trace supervised fine-tuning of Qwen3.5-9B with LoRA using ms-swift.
Targets contain model-generated reasoning followed by the final answer.
The prepared dataset determines the input condition and whether traces
were generated with or without access to the correct answer.
The vision encoder and multimodal connector remain frozen.
Validation is performed separately.

Update the dataset and output paths for each experiment.
Submit from the repository root
'''

#!/bin/bash
#SBATCH -A PAS3526
#SBATCH --partition=quad
#SBATCH --job-name= job-name-here
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=10:00:00


set -e

dataset="PATH_TO_YOUR_DATA"
output_dir="PATH_TO_YOUR_OUTPUT_DIR"

module load miniconda3/24.1.2-py310
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate qwen

cd "$SLURM_SUBMIT_DIR"

swift sft \
    --model Qwen/Qwen3.5-9B \
    --use_hf true \
    --tuner_type lora \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --lora_rank 8 \
    --lora_alpha 16 \
    --dataset "$dataset" \
    --dataloader_num_workers 4 \
    --add_non_thinking_prefix false \
    --loss_scale default \
    --torch_dtype bfloat16 \
    --learning_rate 1e-4 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing true \
    --max_length 8192 \
    --eval_strategy no \
    --split_dataset_ratio 0 \
    --save_strategy steps \
    --save_steps 10 \
    --save_total_limit 2 \
    --logging_steps 10 \
    --warmup_ratio 0.05 \
    --output_dir "$output_dir"