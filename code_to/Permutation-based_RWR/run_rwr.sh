#!/bin/bash

#SBATCH --job-name=rwr_mut
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=10
#SBATCH --partition=long
#SBATCH --qos=users
#SBATCH --account=users
#SBATCH --time=144:0:0
#SBATCH --output=rwr_mut.txt





set -euo pipefail
which conda || true
eval "$(/kuacc/apps/anaconda/2024.10/bin/conda shell.bash hook)"
conda activate re_gbm_170226



in="/kuttam_fg/ntuncbag/idil_data/re_gbm_170226/gbm_tcga_pan_can_atlas_2018/protein_filtered_data_mutations_mucount.txt" 
outdir="/rwr/rwr_patient_graphs_perm"

mkdir -p "$outdir"

awk -F'\t' '
NR>1 { print $1 > ("'"$outdir"'/" $3 ".txt") }
' "$in"
for f in "$outdir"/*.txt; do sort -u "$f" -o "$f"; done

interactome="/hippie.graphml"


for f in "$outdir"/*.txt; do
  bc="$(basename "$f" .txt)"
  python rwr_user.py --interactome "$interactome" --initial_nodes "$f" --iteration 1000
done

