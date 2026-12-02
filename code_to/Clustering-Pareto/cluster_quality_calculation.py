import numpy as np
import pandas as pd
from scipy.stats import entropy
import argparse
from pathlib import Path


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Arguments needed for grid-search in hyperparameter space"
    )

    parser.add_argument(
        "--cvi_path",
        type= Path, 
        required=True,
        help="path to ids and cluster count"
    )
    

    parser.add_argument(
        "--cluster_folder_path",
        type= Path, 
        required=True,
        help="path to cluster solutions folder"
    )

    return parser.parse_args()

def _extract_features(cvi_path):
    cvi = pd.read_csv(cvi_path)
    ids = cvi["job_id"]

    return ids

def _cluster_sizes(ids, cluster_folder_path):
    labels_df = pd.read_csv(f"{cluster_folder_path}/{ids}.csv")
    cluster_sizes = labels_df['labels'].value_counts(sort=False)
    cluster_sizes = cluster_sizes.rename('cluster_size')
    cluster_sizes = cluster_sizes.reset_index()
    cluster_sizes['is_noise'] = cluster_sizes['labels'] == -1 

    return cluster_sizes

def _total_clusters(cluster_sizes):

    non_noise_labels = cluster_sizes.loc[~cluster_sizes["is_noise"], "labels"]
    if non_noise_labels.empty:
        return 0
    return int(non_noise_labels.max()) + 1

def _normalized_cluster_size_entropy(cluster_sizes):

    cluster_sizes = np.array(cluster_sizes, dtype=float)
    p = cluster_sizes / cluster_sizes.sum()
    max_ent = np.log(len(cluster_sizes))
    return entropy(p) / max_ent if max_ent > 0 else 0.0

def group_runs(df, key_cols, ):

    
    df = df.copy()  
    df.insert(0, "group_id", df.groupby(key_cols, dropna=False, sort=False).ngroup())

    groups = df[["group_id", "job_id"]].sort_values(["group_id", "job_id"]).reset_index(drop=True) 

    results = (
    df.drop(columns="job_id")
      .drop_duplicates(subset="group_id")
      .sort_values("group_id")
      .reset_index(drop=True)
    )
    results.insert(1, "n_jobs", results["group_id"].map(groups["group_id"].value_counts()))
    
    return groups, results

def main():
    args = _parse_args()
    cvi_path = args.cvi_path
    cluster_folder_path = args.cluster_folder_path
    output_dir = args.cluster_folder_path.parent
    

    ids = _extract_features(cvi_path)

    results = []
    for row in ids:

        cluster_sizes = _cluster_sizes(row, cluster_folder_path)
        non_noise_sizes = cluster_sizes.loc[~cluster_sizes["is_noise"], "cluster_size"]
        total_clusters = _total_clusters(cluster_sizes)
        median_cluster_size = non_noise_sizes.median()
        normalized_cluster_size_entropy = _normalized_cluster_size_entropy(
            non_noise_sizes
        )

        results.append({
                "job_id": row,
                "median_cluster_size": median_cluster_size,
                "total_cluster_count":total_clusters,
                "normalized_cluster_size_entropy": normalized_cluster_size_entropy,
                "cluster_sizes": non_noise_sizes.to_list(),
            })

    scores_df = pd.DataFrame(results)

    cvi = pd.read_csv(cvi_path)
    solution_scoring = cvi[["job_id", "ari_median", "ami_median"]]
    merged = solution_scoring.merge(scores_df, on=["job_id"], how="left")
    key_cols = ['ari_median', 'ami_median',  'median_cluster_size', 'normalized_cluster_size_entropy']
    groups, merged = group_runs(merged, key_cols)
    
    merged.to_csv(output_dir / "cluster_quality_scores.csv", index=False)
    groups.to_csv(output_dir / 'job_groups.csv', index=False)

if __name__ == "__main__":
    main()