import json
import re
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("/re_gbm")
GRAPH_DIR = Path("/InfoGraph-master/rwr_graph_patient")

GROUP_FILE = BASE / "job_groups.csv"
CLUSTER_DIR = BASE / "cluster"
OUTPUT = BASE / "network_overlap_separation_by_group.csv"

graphs = {}

for file in sorted(GRAPH_DIR.glob("*.json")):
    tumor_id = re.search(r"TCGA-\w{2}-\w{4}-\d{2}", file.name).group()

    with open(file) as f:
        data = json.load(f)

    graphs[tumor_id] = {str(node["id"]) for node in data["nodes"]}

tumor_ids = sorted(graphs)
i_idx, j_idx = np.triu_indices(len(tumor_ids), k=1)

jaccard = np.array([
    len(graphs[tumor_ids[i]] & graphs[tumor_ids[j]]) /
    len(graphs[tumor_ids[i]] | graphs[tumor_ids[j]])
    for i, j in zip(i_idx, j_idx)
])

groups = pd.read_csv(GROUP_FILE, dtype={"job_id": str})
results = []

for row in groups.itertuples(index=False):
    group_id, job_id = row.group_id, row.job_id
    lab = pd.read_csv(CLUSTER_DIR / f"{job_id}.csv")

    id_col = "tumor_id" if "tumor_id" in lab.columns else "patient_id"
    lab[id_col] = lab[id_col].astype(str).str.extract(r"(TCGA-\w{2}-\w{4}-\d{2})", expand=False)

    labels = lab.set_index(id_col)["labels"].loc[tumor_ids].to_numpy()

    valid = (labels != -1) & pd.notna(labels)
    pair_valid = valid[i_idx] & valid[j_idx]

    same = (labels[i_idx] == labels[j_idx]) & pair_valid
    different = (labels[i_idx] != labels[j_idx]) & pair_valid

    if not same.any() or not different.any():
        continue

    within = jaccard[same].mean()
    between = jaccard[different].mean()

    results.append({
        "group_id": group_id,
        "job_id": job_id,
        "n_tumors": int(valid.sum()),
        "n_clusters": len(set(labels[valid])),
        "n_within_pairs": int(same.sum()),
        "n_between_pairs": int(different.sum()),
        "mean_jaccard_within": within,
        "mean_jaccard_between": between,
        "network_overlap_separation": within - between
    })

results = pd.DataFrame(results).sort_values("network_overlap_separation", ascending=False)
results.to_csv(OUTPUT, index=False)

