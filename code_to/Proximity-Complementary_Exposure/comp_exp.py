#!/usr/bin/env python3

import argparse
import re
from collections import deque
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

DEFAULT_BASE = '/re_gbm/network_prox'
DEFAULT_HIPPIE = '/re_gbm/hippie.graphml'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, default=Path(DEFAULT_BASE))
    p.add_argument('--hippie', type=Path, default=Path(DEFAULT_HIPPIE))
    p.add_argument('--outdir', type=Path, default=None)
    p.add_argument('--z-threshold', type=float, default=-2.0)
    p.add_argument('--mode', choices=['hippie', 'kcore'], default='hippie')
    return p.parse_args()


def read_class(path):
    x = pd.read_csv(path, dtype=str).fillna('')
    x['drug_id'] = x['drug_id'].str.strip().str.upper()
    x['target_gene'] = x['target_gene'].str.strip()
    return x


def read_proximities(base, threshold):
    paths = sorted(base.glob('cluster*_BBB_proximity.csv'), key=lambda p: int(re.fullmatch(r'cluster(\d+)_BBB_proximity.csv', p.name).group(1)))
    parts = []

    for path in paths:
        cl = int(re.fullmatch(r'cluster(\d+)_BBB_proximity.csv', path.name).group(1))
        x = pd.read_csv(path, dtype={'drug_id': str, 'drug_name': str})
        x['drug_id'] = x['drug_id'].fillna('').str.strip().str.upper()
        x['z_score'] = pd.to_numeric(x['z_score'], errors='coerce')
        x = x[(x['drug_id'] != '') & (x['z_score'] < threshold)].copy()
        x['cluster'] = cl
        parts.append(x.sort_values('z_score').drop_duplicates('drug_id'))

    return pd.concat(parts, ignore_index=True)


def load_hippie_lcc(path):
    g = nx.read_graphml(path)
    g = nx.Graph(g.to_undirected() if g.is_directed() else g)
    g.remove_edges_from(nx.selfloop_edges(g))
    return g.subgraph(max(nx.connected_components(g), key=len)).copy()


def load_kcore_node_set(base, cluster):
    path = sorted(base.glob(f'cluster_{cluster}_maxcore_k*_nodes.csv'))[0]
    return set(pd.read_csv(path, dtype=str)['node'].dropna().str.strip())


class DistanceEngine:
    def __init__(self, g):
        self.adj = {u: list(g.neighbors(u)) for u in g}
        self.nodes = set(g)
        self.profiles = {}
        self.within = {}

    def mapped(self, targets):
        return frozenset(targets & self.nodes)

    def multi_source_profile(self, sources):
        if sources not in self.profiles:
            d = {u: 0 for u in sources}
            q = deque(sources)

            while q:
                u = q.popleft()
                for v in self.adj[u]:
                    if v not in d:
                        d[v] = d[u] + 1
                        q.append(v)

            self.profiles[sources] = d

        return self.profiles[sources]

    def within_distance(self, sources):
        if sources in self.within:
            return self.within[sources]

        if len(sources) < 2:
            self.within[sources] = np.nan
            return np.nan

        distances = []

        for src in sources:
            visited = {src}
            q = deque([(src, 0)])
            nearest = None

            while q:
                u, dist = q.popleft()

                for v in self.adj[u]:
                    if v in visited:
                        continue
                    if v in sources:
                        nearest = dist + 1
                        break
                    visited.add(v)
                    q.append((v, dist + 1))

                if nearest is not None:
                    break

            if nearest is None:
                self.within[sources] = np.nan
                return np.nan

            distances.append(nearest)

        self.within[sources] = float(np.mean(distances))
        return self.within[sources]

    def separation(self, a, b):
        aa, bb = self.within_distance(a), self.within_distance(b)

        if not (np.isfinite(aa) and np.isfinite(bb)):
            return np.nan, aa, bb, np.nan, np.nan, np.nan

        prof_a, prof_b = self.multi_source_profile(a), self.multi_source_profile(b)
        a_to_b = [prof_b.get(t, np.nan) for t in a]
        b_to_a = [prof_a.get(t, np.nan) for t in b]

        if not (np.isfinite(a_to_b).all() and np.isfinite(b_to_a).all()):
            return np.nan, aa, bb, np.nan, np.nan, np.nan

        dab = (sum(a_to_b) + sum(b_to_a)) / float(len(a_to_b) + len(b_to_a))

        return dab - (aa + bb) / 2, aa, bb, float(np.mean(a_to_b)), float(np.mean(b_to_a)), dab


def main():
    args = parse_args()
    base = args.base
    outdir = args.outdir or base / f'drug_pair_separation_{args.mode}'
    outdir.mkdir(parents=True, exist_ok=True)

    n_drugs = read_class(base / 'final_N_drugs.csv')
    o_drugs = read_class(base / 'final_O_inhibitor_drugs.csv')
    n_ids, o_ids = set(n_drugs['drug_id']), set(o_drugs['drug_id'])
    common = n_ids & o_ids

    combined = pd.concat([n_drugs, o_drugs], ignore_index=True)
    targets = combined.groupby('drug_id')['target_gene'].apply(lambda s: set(s) - {''}).to_dict()
    class_names = combined.groupby('drug_id')['drug_name'].first().to_dict()

    prox = read_proximities(base, args.z_threshold)
    g = load_hippie_lcc(args.hippie)
    hippie_nodes = set(g)
    engine = DistanceEngine(g) if args.mode == 'hippie' else None

    result, qc_rows = [], []

    for cl in range(17):
        subset = prox[prox.cluster == cl]
        n = subset[subset.drug_id.isin(n_ids)].set_index('drug_id')
        o = subset[subset.drug_id.isin(o_ids)].set_index('drug_id')

        core_lcc = load_kcore_node_set(base, cl) & hippie_nodes

        if args.mode == 'kcore':
            engine = DistanceEngine(g.subgraph(core_lcc).copy())

        mapped = {}

        for drug_id in set(n.index) | set(o.index):
            raw = targets.get(drug_id, set())
            used = engine.mapped(raw)
            mapped[drug_id] = used

            qc_rows.append(dict(
                cluster=cl, drug_id=drug_id, drug_name=class_names.get(drug_id, ''),
                category='N;O' if drug_id in common else 'N' if drug_id in n_ids else 'O',
                n_targets_input=len(raw), n_targets_in_hippie_lcc=len(raw & hippie_nodes),
                n_targets_in_cluster_kcore=len(raw & core_lcc), n_targets_in_distance_graph=len(used),
                fraction_targets_in_distance_graph=len(used) / len(raw) if raw else np.nan
            ))

        for id_n, rn in n.iterrows():
            for id_o, ro in o.iterrows():
                if id_n == id_o:
                    continue

                a, b = mapped[id_n], mapped[id_o]
                sab, daa, dbb, dab_a, dab_b, dab = engine.separation(a, b)
                raw_n, raw_o = targets.get(id_n, set()), targets.get(id_o, set())

                reason = ('<2 mapped targets in N drug' if len(a) < 2 else
                          '<2 mapped targets in O drug' if len(b) < 2 else
                          'disconnected graph/undefined distances' if not np.isfinite(sab) else 'ok')

                result.append(dict(
                    cluster=cl,
                    n_drug_id=id_n, n_drug_name=rn.get('drug_name', class_names.get(id_n, '')),
                    o_drug_id=id_o, o_drug_name=ro.get('drug_name', class_names.get(id_o, '')),
                    n_z_score=rn['z_score'], o_z_score=ro['z_score'],
                    n_targets=';'.join(sorted(raw_n)), o_targets=';'.join(sorted(raw_o)),
                    n_targets_mapped=';'.join(sorted(a)), o_targets_mapped=';'.join(sorted(b)),
                    n_targets_mapped_count=len(a), o_targets_mapped_count=len(b),
                    n_targets_in_cluster_core=len(raw_n & core_lcc),
                    o_targets_in_cluster_core=len(raw_o & core_lcc),
                    shared_targets=';'.join(sorted(a & b)), n_shared_targets=len(a & b),
                    d_AA=daa, d_BB=dbb, d_A_to_B=dab_a, d_B_to_A=dab_b, d_AB=dab,
                    separation=sab, pattern='P2_complementary' if sab >= 0 else 'P1_overlapping' if sab < 0 else 'undefined',
                    status=reason
                ))

        engine.profiles.clear()

    res = pd.DataFrame(result)
    qc = pd.DataFrame(qc_rows)

    if res.empty:
        pd.DataFrame(columns=['cluster', 'n_drug_id', 'o_drug_id', 'separation', 'pattern', 'status']).to_csv(outdir / 'all_pairs.csv', index=False)
        pd.DataFrame(columns=['cluster', 'n_drug_id', 'o_drug_id', 'separation']).to_csv(outdir / 'P2_complementary_pairs.csv', index=False)
        pd.DataFrame(columns=['cluster', 'n_drug_id', 'o_drug_id', 'separation']).to_csv(outdir / 'P1_overlapping_pairs.csv', index=False)
        summary = pd.DataFrame({'cluster': range(17), 'n_pairs': 0, 'n_P2': 0, 'n_P1': 0, 'n_undefined': 0})

    else:
        res = res.sort_values(['cluster', 'separation'])
        res.to_csv(outdir / 'all_pairs.csv', index=False)
        res[res.pattern == 'P2_complementary'].to_csv(outdir / 'P2_complementary_pairs.csv', index=False)
        res[res.pattern == 'P1_overlapping'].to_csv(outdir / 'P1_overlapping_pairs.csv', index=False)

        summary = res.groupby('cluster').agg(
            n_pairs=('pattern', 'size'),
            n_P2=('pattern', lambda x: (x == 'P2_complementary').sum()),
            n_P1=('pattern', lambda x: (x == 'P1_overlapping').sum()),
            n_undefined=('pattern', lambda x: (x == 'undefined').sum())
        ).reset_index()

        summary = pd.DataFrame({'cluster': range(17)}).merge(summary, how='left', on='cluster').fillna(0)
        summary = summary.astype(int)

    summary.to_csv(outdir / 'cluster_summary.csv', index=False)
    qc.to_csv(outdir / 'drug_target_coverage.csv', index=False)


if __name__ == '__main__':
    main()

