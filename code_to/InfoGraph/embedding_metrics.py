import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def base_tumor_id(sample_id):
    return sample_id.rsplit("_", 1)[0]

def l2_normalize(x):
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return x / denom


def load_graph_sets(path):
    with open(path, "r") as f:
        obj = json.load(f)

    nodes = {node["id"] for node in obj["nodes"]}
    edges = {tuple(sorted(edge)) for edge in obj["edges"]}

    return nodes, edges


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else np.nan


def build_structure_cache(original_graph_dir, distorted_graph_dir, cache_path):
    cache_path = Path(cache_path)

    if cache_path.exists():
        return pd.read_csv(cache_path, sep="\t")

    original_graph_dir = Path(original_graph_dir)
    distorted_graph_dir = Path(distorted_graph_dir)

    original_cache = {}
    rows = []

    for distorted_path in sorted(distorted_graph_dir.glob("*.json")):
        distorted_id = distorted_path.stem
        tumor_id = base_tumor_id(distorted_id)

        if tumor_id not in original_cache:
            original_cache[tumor_id] = load_graph_sets(
                original_graph_dir / f"{tumor_id}.json"
            )

        original_nodes, original_edges = original_cache[tumor_id]
        distorted_nodes, distorted_edges = load_graph_sets(distorted_path)

        rows.append({
            "distorted_id": distorted_id,
            "tumor_id": tumor_id,
            "node_jaccard": jaccard(original_nodes, distorted_nodes),
            "edge_jaccard": jaccard(original_edges, distorted_edges)
        })

    df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, sep="\t", index=False)

    return df


def evaluate_embeddings(original_embeddings, original_ids,distorted_embeddings, distorted_ids, structure_df=None):

    original_ids = np.asarray(original_ids).astype(str)
    distorted_ids = np.asarray(distorted_ids).astype(str)

    original_embeddings = l2_normalize(np.asarray(original_embeddings))
    distorted_embeddings = l2_normalize(np.asarray(distorted_embeddings))

    original_index = {sample_id: idx for idx, sample_id in enumerate(original_ids)}
    tumor_ids = [base_tumor_id(x) for x in distorted_ids]
    target_indices = np.array([original_index[x] for x in tumor_ids])

    similarity = distorted_embeddings @ original_embeddings.T

    positive_similarity = similarity[np.arange(len(distorted_ids)), target_indices]
    ranks = (similarity > positive_similarity[:, None]).sum(axis=1) + 1

    n_original = len(original_ids)

    positive_mean = positive_similarity.mean()
    negative_mean = (
        (similarity.sum() - positive_similarity.sum()) /
        (similarity.size - len(positive_similarity))
    )

    result = {
        "top1": float(np.mean(ranks == 1)),
        "mrr": float(np.mean(1.0 / ranks)),
        "positive_cosine_mean": float(positive_mean),
        "negative_cosine_mean": float(negative_mean),
        "cosine_gap": float(positive_mean - negative_mean)
    }

    per_graph = pd.DataFrame({
        "distorted_id": distorted_ids,
        "tumor_id": tumor_ids,
        "positive_cosine": positive_similarity,
        "rank": ranks
    })

    if structure_df is not None:
        per_graph = per_graph.merge(structure_df, on=["distorted_id", "tumor_id"], how="left")

        for metric in ["node_jaccard", "edge_jaccard"]:
            result[f"{metric}_spearman"] = float(
                spearmanr(per_graph[metric], per_graph["positive_cosine"],
                          nan_policy="omit").statistic
            )

    return result, per_graph

