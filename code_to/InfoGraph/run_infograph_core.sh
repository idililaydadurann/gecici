#!/bin/bash

#SBATCH --job-name=core
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --account=users
#SBATCH --qos=long
#SBATCH --partition=long
#SBATCH --time=96:0:0
#SBATCH --output=core_refine.txt



PYTHON="/home/iduran23/.conda/envs/infograph_env/bin/python"
$PYTHON --version
$PYTHON -c "import sys; print(sys.executable)"
$PYTHON -c "import torch; print(torch.__version__)"
$PYTHON -c "import torch_geometric; print(torch_geometric.__version__)"

$PYTHON tune_infograph.py \
    --stage core

$PYTHON tune_infograph.py \
  --stage refine \
  --core-results tuning_results/core_results.tsv

$PYTHON select_best.py \
  --results tuning_results/refine_results.tsv \
  --output best_validation_model.tsv

$PYTHON run_final_test.py \
  --best-model best_validation_model.tsv

