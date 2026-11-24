#!/bin/bash

#SBATCH --partition=gpu
#SBATCH --container=el9hw
#SBATCH --gres=gpu:1
#SBATCH --ntasks=4
#SBATCH --mem=132G
#SBATCH --time=6:00:00
#SBATCH --output=vscode_%J_stdout.txt
#SBATCH --error=vscode_%J_stderr.txt

# Load modules and activate environment
module load python/3.10 cuda/12.1
source .venv/bin/activate

python scripts/train_supcon.py --epochs 25 --freeze_epoch 12 --ema_start 8
