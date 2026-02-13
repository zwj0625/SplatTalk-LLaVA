#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree


#SBATCH --job-name=ft-lang-50-658

#SBATCH --output=/coc/flash6/athai6/LLaVA-NeXT/srun_out/%x_%j.out

#SBATCH --error=/coc/flash6/athai6/LLaVA-NeXT/srun_out/%x_%j.err


#SBATCH --partition=overcap

#SBATCH --gpus-per-node="a40:2"

#SBATCH --cpus-per-task=8

#SBATCH --time=48:00:00

#SBATCH --requeue

EXPORT PYTHONUNBUFFERED=True


source /coc/flash6/athai6//miniconda3/bin/activate
conda activate llava

EXPORT WANDB_API_KEY=f360e0a2ef2980d00dc08522aa2b5453383ffe92
EXPORT HOME=/coc/flash6/athai6

# module load cuda/11.6

# export CUDA_HOME=/public/apps/cuda/11.6/
# export CUDA_LAUNCH_BLOCKING=1.



cd /coc/flash6/athai6/LLaVA-NeXT


srun -u bash scripts/train/finetune_ov.sh

