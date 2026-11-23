#!/bin/bash
#SBATCH -J desi_wd_supcon
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%j.out

module load python/3.10 cuda/12.1
source .venv/bin/activate

python scripts/train_supcon.py --epochs 25 --freeze_epoch 12 --ema_start 8
