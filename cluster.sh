#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree


#SBATCH --job-name=ft_llava

#SBATCH --output=%x_%j.out

#SBATCH --error=%x_%j.err


#SBATCH --ntasks=1

#SBATCH --partition=H100

#SBATCH --gpus=1


#SBATCH --mem=128G

#SBATCH --time=7-00:00:00

#SBATCH --requeue
EXPORT PYTHONUNBUFFERED=True


source MINICONDA_PATH
conda activate llava


cd SplatTalk-LLaVA-Inference


srun -u bash scripts/train/finetune_ov.sh