import argparse
import itertools
import time
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import DataLoader

from custom_loader import MyGraphDataset
from embedding_metrics import build_structure_cache, evaluate_embeddings
from infograph_core import InfoGraph, set_seed


DEFAULT_ORIGINAL_DIR = "InfoGraph-master/rwr_graph_patient_perm"
DEFAULT_VALIDATION_DIR = "InfoGraph-master/validation_split"

CHECKPOINT_EPOCHS = [25, 50, 100, 200, 300, 500]


def make_dataset(graph_dir, root_base, split_name, embedding_dim):
    root = str(Path(root_base) / f"{split_name}_edim{embedding_dim}")
    return MyGraphDataset(root=root, graph_dir=graph_dir, embedding_dim=embedding_dim)


def config_id(config):
    c = config
    prior_text = f"prior1_g{c['gamma']}" if c["prior"] else "prior0"

    return (
        f"ed{c['embedding_dim']}_h{c['hidden_dim']}_l{c['num_layers']}"
        f"_lr{c['lr']}_b{c['batch_size']}_{prior_text}_s{c['seed']}"
    ).replace(".", "p")


def append_result(result_file, row):
    result_file = Path(result_file)

    pd.DataFrame([row]).to_csv(
        result_file, sep="\t", index=False,
        mode="a", header=not result_file.exists()
    )


def run_config(config, original_dir, validation_dir, data_root, run_root,
               result_file, structure_df, checkpoint_epochs):

    c = config
    cid = config_id(c)
    run_dir = Path(run_root) / cid
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nCONFIG: {cid}")

    set_seed(c["seed"])

    original_dataset = make_dataset(original_dir, data_root, "original", c["embedding_dim"])
    validation_dataset = make_dataset(validation_dir, data_root, "validation", c["embedding_dim"])

    num_features = max(original_dataset.num_features, 1)
    generator = torch.Generator().manual_seed(c["seed"])

    train_loader = DataLoader(
        original_dataset, batch_size=c["batch_size"],
        shuffle=True, generator=generator
    )

    original_loader = DataLoader(original_dataset, batch_size=128, shuffle=False)
    validation_loader = DataLoader(validation_dataset, batch_size=128, shuffle=False)

    device = torch.device("cpu")

    model = InfoGraph(
        num_features=num_features,
        hidden_dim=c["hidden_dim"],
        num_gc_layers=c["num_layers"],
        prior=c["prior"],
        gamma=c["gamma"]
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=c["lr"])

    loss_log = run_dir / "training_loss.tsv"
    loss_log.write_text("epoch\tloss\n")

    start_time = time.time()

    for epoch in range(1, max(checkpoint_epochs) + 1):

        # Training
        model.train()
        total_loss = 0.0
        total_graphs = 0

        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()

            loss = model(data.x, data.edge_index, data.batch, data.num_graphs)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * data.num_graphs
            total_graphs += data.num_graphs

        epoch_loss = total_loss / total_graphs

        with open(loss_log, "a") as f:
            f.write(f"{epoch}\t{epoch_loss}\n")

        # Validation
        if epoch in checkpoint_epochs:
            model.eval()

            with torch.no_grad():
                original_emb, _, original_ids = model.encoder.get_embeddings(original_loader)
                validation_emb, _, validation_ids = model.encoder.get_embeddings(validation_loader)

            metrics, per_graph = evaluate_embeddings(
                original_emb, original_ids,
                validation_emb, validation_ids,
                structure_df=structure_df
            )

            checkpoint_path = run_dir / f"epoch{epoch}.pt"
            torch.save(model.state_dict(), checkpoint_path)

            per_graph.to_csv(
                run_dir / f"validation_per_graph_epoch{epoch}.tsv",
                sep="\t", index=False
            )

            row = {
                "config_id": cid,
                "epoch": epoch,
                **{k: v for k, v in c.items() if k != "seed"},
                **metrics,
                "elapsed_seconds": time.time() - start_time,
                "checkpoint_path": str(checkpoint_path)
            }

            append_result(result_file, row)

            print(
                f"Epoch={epoch} "
                f"Top1={metrics['top1']:.4f} "
                f"MRR={metrics['mrr']:.4f} "
                f"Gap={metrics['cosine_gap']:.4f}"
            )


def core_grid(seed):
    hidden_dims = [16, 32, 64]
    layers = [2, 3, 4, 5]
    learning_rates = [1e-4, 5e-4, 1e-3, 5e-3]

    configs = []

    for hidden_dim, num_layers, lr in itertools.product(hidden_dims, layers, learning_rates):
        configs.append({
            "embedding_dim": 32,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "lr": lr,
            "batch_size": 128,
            "prior": False,
            "gamma": 0.1,
            "seed": seed
        })

    return configs


def load_best_core(result_file):
    df = pd.read_csv(result_file, sep="\t")
    df = df[df["epoch"] > 0]

    return df.sort_values(
        ["top1", "mrr", "cosine_gap"],
        ascending=False
    ).iloc[0]


def refine_grid(best_core, seed):
    embedding_dims = [16, 32, 64]
    batch_sizes = [32, 64, 128]
    prior_options = [(False, 0.1), (True, 0.01), (True, 0.1), (True, 1.0)]

    configs = []

    for embedding_dim, batch_size, (prior, gamma) in itertools.product(
        embedding_dims, batch_sizes, prior_options
    ):
        configs.append({
            "embedding_dim": embedding_dim,
            "hidden_dim": int(best_core["hidden_dim"]),
            "num_layers": int(best_core["num_layers"]),
            "lr": float(best_core["lr"]),
            "batch_size": batch_size,
            "prior": prior,
            "gamma": gamma,
            "seed": seed
        })

    return configs


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--stage", choices=["core", "refine"], required=True)
    parser.add_argument("--original-dir", default=DEFAULT_ORIGINAL_DIR)
    parser.add_argument("--validation-dir", default=DEFAULT_VALIDATION_DIR)
    parser.add_argument("--data-root", default="./data_grid")
    parser.add_argument("--run-root", default="./tuning_runs")
    parser.add_argument("--results-dir", default="./tuning_results")
    parser.add_argument("--seed", type=int, default=32)
    parser.add_argument("--core-results", default="./tuning_results/core_results.tsv")

    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    structure_df = build_structure_cache(
        args.original_dir,
        args.validation_dir,
        results_dir / "validation_structure.tsv"
    )

    if args.stage == "core":
        configs = core_grid(args.seed)
        result_file = results_dir / "core_results.tsv"

    else:
        best_core = load_best_core(args.core_results)
        configs = refine_grid(best_core, args.seed)
        result_file = results_dir / "refine_results.tsv"

        print("Best core configuration:")
        print(best_core[["hidden_dim", "num_layers", "lr", "epoch",
                         "top1", "mrr", "cosine_gap"]])

    print(f"Number of configurations: {len(configs)}")

    for config in configs:
        run_config(
            config, args.original_dir, args.validation_dir,
            args.data_root, args.run_root, result_file,
            structure_df, CHECKPOINT_EPOCHS
        )

    print(f"Finished. Results: {result_file}")


if __name__ == "__main__":
    main()

