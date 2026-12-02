import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

BASE = Path('/re_gbm')
JOB_GROUPS_PATH = BASE / 'job_groups.csv'
ASSIGNMENT_DIR = BASE / 'cluster'
CVI_PATH = Path('/re_gbm/output/cvi.csv')
GRAPH_DIR = Path('/InfoGraph-master/rwr_graph_patient')
HIPPIE_FILE = Path('/re_gbm/hippie.graphml')
OUTPUT = BASE / 'kcore_concordance_by_group.csv'

MIN_CLUSTERS = 3
MIN_TUMOR_COUNT = 2
K_SELECTION = 'q3'
COUNT_NOISE_AS_ZERO = True
RESUME = True
LIMIT_JOBS = None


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


def load_hippie():
    graph = nx.read_graphml(HIPPIE_FILE)
    graph = nx.Graph(graph.to_undirected() if graph.is_directed() else graph)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    graph = graph.subgraph(max(nx.connected_components(graph), key=len)).copy()

    nodes = list(graph.nodes)
    lookup = {name: i for i, name in enumerate(nodes)}
    adjacency = [[lookup[nbr] for nbr in graph.neighbors(node)] for node in nodes]

    return lookup, adjacency


def source_distance_profile(adjacency, source_indices):
    n = len(adjacency)
    sources = list(dict.fromkeys(source_indices))

    distance = np.full(n, -1, dtype=np.int16)
    owner = np.full(n, -1, dtype=np.int32)

    distance[sources] = 0
    owner[sources] = sources

    q = deque(sources)
    nearest_other = {s: float('inf') for s in sources}

    while q:
        u = q.popleft()
        du, ou = int(distance[u]), int(owner[u])

        for v in adjacency[u]:
            if distance[v] == -1:
                distance[v] = du + 1
                owner[v] = ou
                q.append(v)

            elif owner[v] != ou:
                ov = int(owner[v])
                candidate = du + int(distance[v]) + 1
                nearest_other[ou] = min(nearest_other[ou], candidate)
                nearest_other[ov] = min(nearest_other[ov], candidate)

    within = [d for d in nearest_other.values() if np.isfinite(d)]
    d_within = float(np.mean(within)) if within else np.nan
    distance[distance == -1] = 32767

    return distance, d_within


def build_min2_core(tumor_ids, patient_graphs):
    node_counts, edges = Counter(), set()

    for tid in tumor_ids:
        nodes, tumor_edges = patient_graphs[tid]
        node_counts.update(nodes)
        edges.update(tumor_edges)

    kept = {gene for gene, count in node_counts.items() if count >= MIN_TUMOR_COUNT}

    G = nx.Graph()
    G.add_nodes_from(kept)
    G.add_edges_from((a, b) for a, b in edges if a in kept and b in kept)

    if G.number_of_edges() == 0:
        return None, 0, len(kept), 0

    coreness = nx.core_number(G)
    values = list(coreness.values())
    k = int(np.median(values)) if K_SELECTION == 'median' else int(np.quantile(values, 0.75))
    k = max(1, k)

    core = nx.k_core(G, k=k, core_number=coreness)

    return set(core.nodes), k, len(kept), G.number_of_edges()


def score_solution(assignments, patient_graphs, tumor_profiles, lookup, adjacency):
    labels = assignments.set_index('tumor_id')['labels'].to_dict()
    grouped = defaultdict(list)

    for tid, cluster in labels.items():
        if cluster != -1:
            grouped[cluster].append(tid)

    core_profiles, core_sizes, k_selected = {}, {}, {}
    missing_cores = []

    for cid, members in sorted(grouped.items()):
        core, k, _, _ = build_min2_core(members, patient_graphs)

        idx = np.array([lookup[g] for g in sorted(core or []) if g in lookup], dtype=np.int32)

        if len(idx) < 2:
            missing_cores.append(cid)
            continue

        dist, d_aa = source_distance_profile(adjacency, idx)

        if not np.isfinite(d_aa):
            missing_cores.append(cid)
            continue

        core_profiles[cid] = (idx, dist, d_aa)
        core_sizes[cid] = len(idx)
        k_selected[cid] = k

    correct = n_evaluable = n_ties = invalid_tumors = 0

    for tid, actual in labels.items():
        if actual == -1:
            continue

        idx_tumor, tumor_dist, d_bb = tumor_profiles[tid]

        if len(idx_tumor) < 2 or not np.isfinite(d_bb) or not core_profiles:
            invalid_tumors += 1
            continue

        comparisons = []

        for cid, (idx_core, core_dist, d_aa) in core_profiles.items():
            d_ab = (float(tumor_dist[idx_core].sum()) + float(core_dist[idx_tumor].sum())) / (len(idx_core) + len(idx_tumor))
            s_ab = d_ab - (d_aa + d_bb) / 2.0
            comparisons.append((s_ab, cid))

        comparisons.sort()

        n_ties += int(sum(abs(s - comparisons[0][0]) <= 1e-12 for s, _ in comparisons) > 1)
        n_evaluable += 1
        correct += int(comparisons[0][1] == actual)

    total_assigned = len(labels)
    noise_tumors = sum(x == -1 for x in labels.values())
    denominator = total_assigned if COUNT_NOISE_AS_ZERO else total_assigned - noise_tumors

    return {
        'total_tumors': total_assigned,
        'noise_tumors': noise_tumors,
        'total_cluster_count': len(grouped),
        'n_cores_constructed': len(core_profiles),
        'missing_core_clusters': ';'.join(map(str, missing_cores)),
        'all_clusters_have_core': not missing_cores,
        'n_evaluable_tumors': n_evaluable,
        'n_unevaluable_nonnoise_tumors': invalid_tumors,
        'n_minimum_ties': n_ties,
        'n_correct_own_core': correct,
        'concordance_denominator': denominator,
        'kcore_concordance_score': correct / denominator if denominator else np.nan,
        'k_selection': K_SELECTION,
        'min_tumor_count': MIN_TUMOR_COUNT,
        'median_selected_k_across_clusters': float(np.median(list(k_selected.values()))) if k_selected else np.nan,
        'min_core_size_hippie': min(core_sizes.values(), default=np.nan)
    }


def write_checkpoint(rows):
    temp = OUTPUT.with_name(OUTPUT.name + '.tmp')
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(OUTPUT)


def main():
    groups = pd.read_csv(JOB_GROUPS_PATH, dtype={'group_id': str, 'job_id': str})
    representative = groups.drop_duplicates(subset='group_id', keep='first')

    jobs = representative['job_id'].tolist()[:LIMIT_JOBS]
    group_by_job = dict(zip(representative['job_id'], representative['group_id']))

    ari_by_job = {}

    if CVI_PATH.is_file():
        cvi = pd.read_csv(CVI_PATH, dtype={'job_id': str})
        ari_by_job = dict(zip(cvi['job_id'], pd.to_numeric(cvi['ari_median'], errors='coerce')))

    rows = pd.read_csv(OUTPUT, dtype={'group_id': str, 'job_id': str}).to_dict('records') if RESUME and OUTPUT.exists() else []

    processed = {r['group_id'] for r in rows}
    pending = [jid for jid in jobs if group_by_job[jid] not in processed]

    if not pending:
        return

    pending_paths = {jid: ASSIGNMENT_DIR / f'{jid}.csv' for jid in pending}
    needed = set()

    for path in pending_paths.values():
        needed.update(pd.read_csv(path, usecols=['tumor_id'])['tumor_id'].astype(str))

    patient_graphs = {tid: load_patient_graph(GRAPH_DIR / f'{tid}.json') for tid in sorted(needed)}

    lookup, adjacency = load_hippie()
    tumor_profiles = {}

    for tid in sorted(needed):
        idx = np.array([lookup[g] for g in sorted(patient_graphs[tid][0]) if g in lookup], dtype=np.int32)

        if len(idx) >= 2:
            dist, d_bb = source_distance_profile(adjacency, idx)
        else:
            dist, d_bb = np.zeros(len(adjacency), dtype=np.int16), np.nan

        tumor_profiles[tid] = (idx, dist, d_bb)

    for jid in pending:
        a = pd.read_csv(pending_paths[jid], usecols=['tumor_id', 'labels'], dtype={'tumor_id': str})
        a['labels'] = a['labels'].astype(int)

        n_clusters = a.loc[a['labels'] != -1, 'labels'].nunique()

        if n_clusters < MIN_CLUSTERS:
            result = {
                'total_cluster_count': n_clusters,
                'kcore_concordance_score': np.nan,
                'eligibility': 'too_few_clusters'
            }
        else:
            result = score_solution(a, patient_graphs, tumor_profiles, lookup, adjacency)
            result['eligibility'] = 'eligible' if result['all_clusters_have_core'] else 'incomplete_cores'

        raw_ari = ari_by_job.get(jid, np.nan)
        stability = np.clip(raw_ari, 0, 1)

        rows.append({
            'group_id': group_by_job[jid],
            'job_id': jid,
            'assignment_file': str(pending_paths[jid]),
            'ari_median': raw_ari,
            'stability_score': stability,
            **result
        })

        write_checkpoint(rows)


if __name__ == '__main__':
    main()

