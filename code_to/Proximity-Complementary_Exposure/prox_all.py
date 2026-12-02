#!/usr/bin/env python2

import sys
import csv
import glob
import math
import multiprocessing as mp
import networkx as nx
from toolbox import wrappers

BASE = "/re_gbm"
PROX = BASE + "/network_prox"

HIPPIE = BASE + "/hippie.graphml"
DRUGS = PROX + "/approved_BBB_drug_targets_symbols.csv"

N_RANDOM = 1000
N_WORKERS = 10
SEED = 452456

cluster_id = int(sys.argv[1])

G = nx.Graph(nx.read_graphml(HIPPIE))
G.remove_edges_from(G.selfloop_edges())
G = G.subgraph(max(nx.connected_components(G), key=len)).copy()

files = glob.glob(PROX + "/cluster_%d_maxcore_k*_nodes.csv" % cluster_id)

with open(files[0], "rb") as f:
    cluster_genes = {row["node"] for row in csv.DictReader(f) if row["node"]}

cluster_genes = sorted(cluster_genes & set(G.nodes()))

drug_sets, drug_names = {}, {}

with open(DRUGS, "rb") as f:
    for row in csv.DictReader(f):
        drug, gene = row["drug_id"], row["target_gene"]
        drug_names[drug] = row["drug_name"]

        if gene in G:
            drug_sets.setdefault(drug, set()).add(gene)

drug_ids = sorted(drug_sets)


def calculate_drug(drug):
    genes = sorted(drug_sets[drug])
    d, z, (mean, sd) = wrappers.calculate_proximity(G, genes, cluster_genes, n_random=N_RANDOM, min_bin_size=100, seed=SEED)

    return {
        "cluster": cluster_id,
        "drug_id": drug,
        "drug_name": drug_names[drug],
        "n_targets": len(genes),
        "targets": ";".join(genes),
        "distance": d,
        "z_score": z,
        "random_mean": mean,
        "random_sd": sd
    }


pool = mp.Pool(processes=N_WORKERS)
results = pool.map(calculate_drug, drug_ids)
pool.close()
pool.join()


def sort_z(row):
    try:
        z = float(row["z_score"])
        return z if not math.isnan(z) else float("inf")
    except (TypeError, ValueError):
        return float("inf")


results.sort(key=sort_z)

columns = ["cluster", "drug_id", "drug_name", "n_targets", "targets", "distance", "z_score", "random_mean", "random_sd"]

output = PROX + "/cluster%d_BBB_proximity.csv" % cluster_id

with open(output, "wb") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(results)

