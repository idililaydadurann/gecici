import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

CLUSTER_FILE = Path('/re_gbm/cluster/de5772783b13833dffbd9e14d23d0029d5b3d8b4.csv')
GRAPH_DIR = Path('/re_gbm/InfoGraph-master/rwr_graph_patient')
BASE_OUT_DIR = Path('/InfoGraph-master/cluster_aggregated_networks_primary_4met')
MIN2_OUT_DIR = Path('/InfoGraph-master/cluster_aggregated_networks_primary_min2tumors_4met')
KCORE_OUT_DIR = MIN2_OUT_DIR / 'kcore_results'

MIN_TUMOR_COUNT = 2

for path in (BASE_OUT_DIR, MIN2_OUT_DIR, KCORE_OUT_DIR):
    path.mkdir(parents=True, exist_ok=True)

labels = pd.read_csv(CLUSTER_FILE, dtype={'tumor_id': str})
labels = labels.rename(columns={'label': 'labels'})
labels['tumor_id'] = labels['tumor_id'].str.strip()
labels['patient_id'] = labels['tumor_id'].str.rsplit('-', n=1).str[0]
labels['labels'] = labels['labels'].astype(int)
labels = labels[['tumor_id', 'labels', 'patient_id']]
labels.to_csv(MIN2_OUT_DIR / 'cluster_assignments_with_patient_id.csv', index=False)
labels = labels[labels['labels'] != -1]


def load_patient_graph(path):
    with path.open() as f:
        obj = json.load(f)

    nodes = {str(n['id'] if isinstance(n, dict) else n).strip() for n in obj['nodes']}
    nodes.discard('')
    edges = set()

    for e in obj['edges']:
        a, b = (e['source'], e['target']) if isinstance(e, dict) else e[:2]
        a, b = str(a).strip(), str(b).strip()
        if a != b and a in nodes and b in nodes:
            edges.add(tuple(sorted((a, b))))

    return nodes, edges


aggregation_summary = []
kcore_summary = []

for cluster_id, cluster_df in labels.groupby('labels', sort=True):
    tumors = cluster_df['tumor_id'].tolist()
    n = len(tumors)
    node_counts, edge_counts = Counter(), Counter()

    for tumor_id in tumors:
        nodes, edges = load_patient_graph(GRAPH_DIR / f'{tumor_id}.json')
        node_counts.update(nodes)
        edge_counts.update(edges)

    node_df = pd.DataFrame([
        [cluster_id, node, count, n, count / n, 100 * count / n]
        for node, count in node_counts.items()
    ], columns=['cluster', 'node', 'tumor_count', 'cluster_tumors', 'fraction_tumors', 'percent_tumors'])

    edge_df = pd.DataFrame([
        [cluster_id, a, b, f'{a}--{b}', count, n, count / n, 100 * count / n]
        for (a, b), count in edge_counts.items()
    ], columns=['cluster', 'source', 'target', 'edge', 'tumor_count', 'cluster_tumors',
                'fraction_tumors', 'percent_tumors'])

    node_df = node_df.sort_values(['tumor_count', 'node'], ascending=[False, True]).reset_index(drop=True)
    edge_df = edge_df.sort_values(['tumor_count', 'source', 'target'], ascending=[False, True, True]).reset_index(drop=True)

    node_df.to_csv(BASE_OUT_DIR / f'cluster_{cluster_id}_nodes.csv', index=False)
    edge_df.to_csv(BASE_OUT_DIR / f'cluster_{cluster_id}_edges.csv', index=False)

    nodes_min2 = node_df[node_df['tumor_count'] >= MIN_TUMOR_COUNT].copy()
    kept_nodes = set(nodes_min2['node'])
    edges_min2 = edge_df[edge_df['source'].isin(kept_nodes) & edge_df['target'].isin(kept_nodes)].copy()

    nodes_min2.to_csv(MIN2_OUT_DIR / f'cluster_{cluster_id}_nodes.csv', index=False)
    edges_min2.to_csv(MIN2_OUT_DIR / f'cluster_{cluster_id}_edges.csv', index=False)

    aggregation_summary.append(dict(
        cluster=cluster_id, tumors_in_cluster_file=n, tumor_graphs_found=n,
        missing_graphs=0, aggregated_nodes=len(node_df), aggregated_edges=len(edge_df),
        min2_nodes=len(nodes_min2), min2_edges=len(edges_min2)
    ))

    G = nx.Graph()
    G.add_nodes_from(kept_nodes)
    G.add_edges_from(edges_min2[['source', 'target']].itertuples(index=False, name=None))

    core_numbers = nx.core_number(G)
    values = list(core_numbers.values())
    median_core = float(np.median(values))
    q3_core = float(np.quantile(values, 0.75))
    K = max(1, int(q3_core))

    G_core = nx.k_core(G, k=K, core_number=core_numbers)
    core_nodes = set(G_core.nodes())

    nodes_min2['core_number'] = nodes_min2['node'].map(core_numbers).astype(int)
    nodes_min2 = nodes_min2.sort_values(['core_number', 'tumor_count'], ascending=False).reset_index(drop=True)

    distribution = nodes_min2.groupby('core_number').size().reset_index(name='n_nodes')
    k_nodes = nodes_min2[nodes_min2['node'].isin(core_nodes)]
    k_edges = edges_min2[edges_min2['source'].isin(core_nodes) & edges_min2['target'].isin(core_nodes)]

    nodes_min2.to_csv(KCORE_OUT_DIR / f'cluster_{cluster_id}_nodes_with_coreness.csv', index=False)
    distribution.to_csv(KCORE_OUT_DIR / f'cluster_{cluster_id}_core_distribution.csv', index=False)
    k_nodes.to_csv(KCORE_OUT_DIR / f'cluster_{cluster_id}_maxcore_k{K}_nodes.csv', index=False)
    k_edges.to_csv(KCORE_OUT_DIR / f'cluster_{cluster_id}_maxcore_k{K}_edges.csv', index=False)

    kcore_summary.append(dict(
        cluster=cluster_id, tumors=n, graphs_found=n,
        min2_nodes=G.number_of_nodes(), min2_edges=G.number_of_edges(),
        median_core=median_core, q3_core=q3_core, selected_k=K, max_core=max(values),
        selected_kcore_nodes=G_core.number_of_nodes(), selected_kcore_edges=G_core.number_of_edges()
    ))

pd.DataFrame(aggregation_summary).to_csv(MIN2_OUT_DIR / 'cluster_network_summary.csv', index=False)
pd.DataFrame(kcore_summary).to_csv(KCORE_OUT_DIR / 'kcore_summary.csv', index=False)

