"""Node and pair metrics for every year of the migration network.

Inputs : data/edges*.csv, features/backbone_edges*.csv (src/backbone.py)
         features/communities.csv (optional, from Ramazan)
Outputs: features/node_metrics*.csv, features/pair_metrics*.csv

Which graph each metric uses:
  full weighted graph : in_str, out_str, net_mig, pagerank, cosine_sim, reciprocity
  backbone            : betweenness, closeness (distance = mean_flow/flow),
                        in_deg_bb, out_deg_bb, clustering_bb
The full graph is almost complete (density ~ 1), so path-based metrics are
only meaningful on the backbone.

Usage:
  python src/metrics.py --sample
"""
import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODES = list(range(1, 82))


def build_graph(edges: pd.DataFrame) -> nx.DiGraph:
    """dist = mean_flow / flow: an edge with the average flow has length 1,
    a stronger edge is shorter. Same ranking as 1/flow, readable scale."""
    g = nx.DiGraph()
    g.add_nodes_from(CODES)
    pos = edges[edges["flow"] > 0]
    mean_flow = pos["flow"].mean() if len(pos) else 1.0
    for s, d, w in pos[["src_code", "dst_code", "flow"]].itertuples(index=False):
        g.add_edge(int(s), int(d), weight=float(w), dist=mean_flow / w)
    return g


def node_metrics_year(year, full: pd.DataFrame, bb: pd.DataFrame) -> pd.DataFrame:
    g_full = build_graph(full)
    g_bb = build_graph(bb[bb["in_backbone"] == 1])

    in_str = dict(g_full.in_degree(weight="weight"))
    out_str = dict(g_full.out_degree(weight="weight"))
    pr = nx.pagerank(g_full, alpha=0.85, weight="weight")
    btw = nx.betweenness_centrality(g_bb, weight="dist", normalized=True)
    # networkx closeness on a DiGraph uses incoming distances: how easily
    # migrants from the rest of the country reach this province.
    clo = nx.closeness_centrality(g_bb, distance="dist")
    clu = nx.clustering(g_bb)

    rows = []
    for c in CODES:
        rows.append({
            "year": year, "code": c,
            "in_str": in_str[c], "out_str": out_str[c],
            "net_mig": in_str[c] - out_str[c],
            "pagerank": pr[c], "betweenness": btw[c], "closeness": clo[c],
            "in_deg_bb": g_bb.in_degree(c), "out_deg_bb": g_bb.out_degree(c),
            "clustering_bb": clu[c],
        })
    return pd.DataFrame(rows)


def pair_metrics_year(year, full: pd.DataFrame, bb: pd.DataFrame) -> pd.DataFrame:
    idx = {c: i for i, c in enumerate(CODES)}
    n = len(CODES)
    w = np.zeros((n, n))
    for s, d, f in full[["src_code", "dst_code", "flow"]].itertuples(index=False):
        w[idx[s], idx[d]] = f

    # migration profile of a province = [where it sends, where it receives from]
    profile = np.hstack([w, w.T])
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    cos = {}
    for i, j in pairs:
        if (j, i) in cos:
            cos[(i, j)] = cos[(j, i)]
            continue
        # leave out the i and j columns so the pair's own flow does not count
        mask = np.ones(2 * n, bool)
        mask[[i, j, n + i, n + j]] = False
        a, b = profile[i, mask], profile[j, mask]
        den = np.linalg.norm(a) * np.linalg.norm(b)
        cos[(i, j)] = float(a @ b / den) if den else 0.0

    in_bb = set(map(tuple, bb.loc[bb["in_backbone"] == 1, ["src_code", "dst_code"]].values))
    rows = []
    for i, j in pairs:
        s, d = CODES[i], CODES[j]
        hi = max(w[i, j], w[j, i])
        rows.append({
            "year": year, "src_code": s, "dst_code": d,
            "in_backbone": int((s, d) in in_bb),
            "cosine_sim": cos[(i, j)],
            "reciprocity": min(w[i, j], w[j, i]) / hi if hi else 0.0,
        })
    return pd.DataFrame(rows)


def add_communities(node: pd.DataFrame, pair: pd.DataFrame, path: Path):
    """Merge Ramazan's communities if the file exists, otherwise leave NaN."""
    if path.exists():
        comm = pd.read_csv(path)[["year", "code", "comm_leiden", "comm_louvain_sym"]]
        node = node.merge(comm, on=["year", "code"], how="left")
        lei = comm.set_index(["year", "code"])["comm_leiden"]
        a = lei.reindex(list(zip(pair["year"], pair["src_code"]))).values
        b = lei.reindex(list(zip(pair["year"], pair["dst_code"]))).values
        pair["same_comm"] = np.where(pd.isna(a) | pd.isna(b), np.nan, (a == b).astype(float))
    else:
        node["comm_leiden"] = np.nan
        node["comm_louvain_sym"] = np.nan
        pair["same_comm"] = np.nan
    return node, pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="use *_sample files")
    args = ap.parse_args()
    sfx = "_sample" if args.sample else ""

    edges = pd.read_csv(ROOT / "data" / f"edges{sfx}.csv")
    bb = pd.read_csv(ROOT / "features" / f"backbone_edges{sfx}.csv")

    nodes, pairs = [], []
    for y in sorted(edges["year"].unique()):
        e_y, b_y = edges[edges["year"] == y], bb[bb["year"] == y]
        nodes.append(node_metrics_year(y, e_y, b_y))
        pairs.append(pair_metrics_year(y, e_y, b_y))
        print("done", y)

    node, pair = add_communities(pd.concat(nodes), pd.concat(pairs),
                                 ROOT / "features" / "communities.csv")
    node.to_csv(ROOT / "features" / f"node_metrics{sfx}.csv", index=False, float_format="%.6g")
    pair.to_csv(ROOT / "features" / f"pair_metrics{sfx}.csv", index=False, float_format="%.6g")
    print(len(node), "node rows,", len(pair), "pair rows")


if __name__ == "__main__":
    main()
