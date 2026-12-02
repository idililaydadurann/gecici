import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import DataLoader

from custom_loader import MyGraphDataset
from embedding_metrics import build_structure_cache, evaluate_embeddings
from infograph_core import InfoGraph, set_seed


DEFAULT_ORIGINAL_DIR = "/InfoGraph-master/rwr_graph_patient_perm"
DEFAULT_TEST_DIR = "/InfoGraph-master/test_split"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--best-model", required=True)
    parser.add_argument("--original-dir", default=DEFAULT_ORIGINAL_DIR)
    parser.add_argument("--test-dir", default=DEFAULT_TEST_DIR)
    parser.add_argument("--data-root", default="./data_grid")
    parser.add_argument("--output-dir", default="./final_test")
    args = parser.parse_args()

    best = pd.read_csv(args.best_model, sep="\t").iloc[0]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    embedding_dim = int(best["embedding_dim"])
    hidden_dim = int(best["hidden_dim"])
    num_layers = int(best["num_layers"])
    prior = str(best["prior"]).lower() == "true"
    gamma = float(best["gamma"])
    seed = int(best.get("seed", 32))

    set_seed(seed)

    original_dataset = MyGraphDataset(
        root=f"{args.data_root}/original_edim{embedding_dim}",
        graph_dir=args.original_dir, embedding_dim=embedding_dim
    )

    test_dataset = MyGraphDataset(
        root=f"{args.data_root}/test_edim{embedding_dim}",
        graph_dir=args.test_dir, embedding_dim=embedding_dim
    )

    original_loader = DataLoader(original_dataset, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    model = InfoGraph(
        num_features=max(original_dataset.num_features, 1),
        hidden_dim=hidden_dim, num_gc_layers=num_layers,
        prior=prior, gamma=gamma
    )

    model.load_state_dict(torch.load(best["checkpoint_path"], map_location="cpu"))
    model.eval()

    with torch.no_grad():
        original_emb, _, original_ids = model.encoder.get_embeddings(original_loader)
        test_emb, _, test_ids = model.encoder.get_embeddings(test_loader)

    np.save(output_dir / "original_embeddings.npy", original_emb)
    np.save(output_dir / "original_ids.npy", np.asarray(original_ids))
    np.save(output_dir / "test_embeddings.npy", test_emb)
    np.save(output_dir / "test_ids.npy", np.asarray(test_ids))

    structure_df = build_structure_cache(
        args.original_dir, args.test_dir, output_dir / "test_structure.tsv"
    )

    metrics, per_graph = evaluate_embeddings(
        original_emb, original_ids, test_emb, test_ids, structure_df=structure_df
    )

    result = {
        "config_id": best["config_id"],
        "epoch": int(best["epoch"]),
        "embedding_dim": embedding_dim,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "lr": float(best["lr"]),
        "batch_size": int(best["batch_size"]),
        "prior": prior,
        "gamma": gamma,
        **metrics,
        "checkpoint_path": best["checkpoint_path"]
    }

    pd.DataFrame([result]).to_csv(output_dir / "final_test_metrics.tsv", sep="\t", index=False)
    per_graph.to_csv(output_dir / "final_test_per_graph.tsv", sep="\t", index=False)

    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

