import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("/scratch/iduran23/re_gbm")
OUT = BASE / "pareto_4metrics_minmax"
OUT.mkdir(exist_ok=True)

quality = pd.read_csv(BASE / "cluster_quality_scores.csv")
kcore = pd.read_csv(BASE / "kcore_concordance_by_group.csv", dtype={"job_id": str})
overlap = pd.read_csv(BASE / "network_overlap_separation_by_group.csv", dtype={"job_id": str})

METRICS = [
    "ari_median",
    "normalized_cluster_size_entropy",
    "kcore_concordance_score",
    "network_overlap_separation"
]

df = quality[["group_id", "ari_median", "normalized_cluster_size_entropy"]].merge(
    kcore[["group_id", "job_id", "kcore_concordance_score", "eligibility"]],
    on="group_id", how="inner"
)

df = df.merge(
    overlap[["group_id", "job_id", "network_overlap_separation"]],
    on=["group_id", "job_id"], how="inner"
)

df[METRICS] = df[METRICS].apply(pd.to_numeric, errors="coerce")
df = df.dropna(subset=METRICS).reset_index(drop=True)


def pareto_front(values):
    return np.array([
        not (np.all(values >= v, axis=1) & np.any(values > v, axis=1)).any()
        for v in values
    ])


original_values = df[METRICS].to_numpy(dtype=float)
df["pareto_optimal"] = pareto_front(original_values)

mins = df[METRICS].min()
maxs = df[METRICS].max()
ranges = maxs - mins

scaled = (df[METRICS] - mins) / ranges
df[[m + "_scaled" for m in METRICS]] = scaled

df["distance_to_ideal"] = np.linalg.norm(scaled.to_numpy() - 1, axis=1)
df["distance_original"] = np.linalg.norm(original_values - 1, axis=1)

front = df[df["pareto_optimal"]].sort_values(["distance_to_ideal", "group_id"]).reset_index(drop=True)
front["pareto_rank"] = np.arange(1, len(front) + 1)

best = front.head(1)
best_original = front.nsmallest(1, "distance_original")

df.sort_values("distance_to_ideal").to_csv(OUT / "all_solutions_with_pareto.csv", index=False)
front.to_csv(OUT / "pareto_front_minmax.csv", index=False)
best.to_csv(OUT / "best_solution_minmax.csv", index=False)
pd.DataFrame({"minimum": mins, "maximum": maxs, "range": ranges}).to_csv(OUT / "scaling_ranges.csv")

print(best[["group_id", "job_id"] + METRICS + ["distance_to_ideal"]].to_string(index=False))

