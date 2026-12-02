#!/bin/bash

#SBATCH --job-name=filter_mut
#SBATCH --nodes=1
#SBATCH --partition=short
#SBATCH --qos=users
#SBATCH --account=users
#SBATCH --time=1:0:0
#SBATCH --output=filter_mut.txt


awk -F'\t' -v OFS='\t' '
BEGIN{
  pat="(missense_variant|frameshift_variant|inframe_insertion|inframe_deletion|stop_gained|stop_lost|start_lost|splice_acceptor_variant|splice_donor_variant|transcript_ablation|protein_altering_variant|Missense_Mutation|Nonsense_Mutation)"
}
NR==1 { print $1,$2,$17,$9; next }
$9 ~ pat { print $1,$2,$17,$9 }
' "/gbm_tcga_pan_can_atlas_2018/data_mutations.txt" > "/gbm_tcga_pan_can_atlas_2018/protein_filtered_data_mutations.txt"


in="/gbm_tcga_pan_can_atlas_2018/protein_filtered_data_mutations.txt"
out="/re_gbm_170226/gbm_tcga_pan_can_atlas_2018/protein_filtered_data_mutations_gt20.txt"

awk -F'\t' -v OFS='\t' '
NR==1 { header=$0; next }
{
  key=$3
  cnt[key]++
  lines[NR]=$0
  who[NR]=key
}
END{
  print header
  for(n in who){
    key=who[n]
    if(cnt[key] > 19) print lines[n]
  }
}
' "$in" > "$out"

rm "$in"

in="/gbm_tcga_pan_can_atlas_2018/protein_filtered_data_mutations_gt20.txt"
out="/gbm_tcga_pan_can_atlas_2018/protein_filtered_data_mutations_mucount.txt"


awk -F'\t' -v OFS='\t' '
NR==1 { header=$0; next }
{
  key=$3
  cnt[key]++
  lines[NR]=$0
  who[NR]=key
}
END{
  print header
  for(n in who){
    key=who[n]
    if(cnt[key] < 500) print lines[n]
  }
}
' "$in" > "$out"

rm "$in"

