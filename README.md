# Chest-ICPO

## Zero-shot Evaluation

You can specify the model name and optionall the lora path in the script:

```bash
sbatch scripts/eval/evaluation.sh
```

## SFT training

```bash
sbatch scripts/sft/sft_lora.sh # train label only
‎sbatch scripts/sft/sft_lora_traces.sh‎ # train with reasoning traces‎
```

## RL training

```bash
sbatch scripts/rl/train_grpo_base.sbatch # train on base model
sbatch scripts/rl/train_grpo_sft.sbatch # train on SFT checkpoint
```

