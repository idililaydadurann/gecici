#!/bin/bash

#SBATCH --job-name=GBM_prox
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --account=users
#SBATCH --qos=users
#SBATCH --partition=mid
#SBATCH --time=08:00:00
#SBATCH --output=proximity_all.log
#SBATCH --open-mode=append

set -e

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate proximity

python --version
python -u prox_all.py "$1"


