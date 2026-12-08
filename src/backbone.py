"""Disparity filter backbone for the directed, weighted migration network.

Serrano, Boguna & Vespignani (2009), PNAS 106(16).

For an edge i -> j with weight w:
  out side: p = w / s_out(i),  alpha_out = (1 - p) ** (k_out(i) - 1)
  in side : p = w / s_in(j),   alpha_in  = (1 - p) ** (k_in(j) - 1)
The edge is kept if it is significant on at least one side (OR rule):
  min(alpha_out, alpha_in) < alpha

Usage:
  python src/backbone.py --edges data/edges_sample.csv --alpha 0.05
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _side_alpha(w, strength, degree):
    """alpha = (1 - w/s)^(k-1). A node with a single edge keeps it (alpha = 0)."""
    p = w / strength
    alpha = (1.0 - p) ** (degree - 1)
    return alpha.where(degree > 1, 0.0)


def disparity_filter(edges: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Return every edge with alpha_out, alpha_in and in_backbone (0/1).

    `edges` must have the columns year, src_code, dst_code, flow.
    Edges with flow == 0 are not part of the network and are dropped first.
    """
    df = edges[edges["flow"] > 0].copy()
    by_src = df.groupby(["year", "src_code"])["flow"]
    by_dst = df.groupby(["year", "dst_code"])["flow"]

    df["alpha_out"] = _side_alpha(df["flow"], by_src.transform("sum"), by_src.transform("count"))
    df["alpha_in"] = _side_alpha(df["flow"], by_dst.transform("sum"), by_dst.transform("count"))
    df["in_backbone"] = (df[["alpha_out", "alpha_in"]].min(axis=1) < alpha).astype(int)
    return df


def summary(bb: pd.DataFrame) -> pd.DataFrame:
    """Per year: how many edges and how much flow the backbone keeps."""
    kept = bb[bb["in_backbone"] == 1]
    out = pd.DataFrame({
        "edges_all": bb.groupby("year").size(),
        "edges_bb": kept.groupby("year").size(),
        "flow_all": bb.groupby("year")["flow"].sum(),
        "flow_bb": kept.groupby("year")["flow"].sum(),
    })
    out["edge_share"] = (out["edges_bb"] / out["edges_all"]).round(3)
    out["flow_share"] = (out["flow_bb"] / out["flow_all"]).round(3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default=ROOT / "data" / "edges.csv")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    edges = pd.read_csv(args.edges)
    bb = disparity_filter(edges, args.alpha)

    out = Path(args.out) if args.out else ROOT / "features" / (
        "backbone_edges_sample.csv" if "sample" in str(args.edges) else "backbone_edges.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["year", "src_code", "dst_code", "flow", "alpha_out", "alpha_in", "in_backbone"]
    bb[cols].to_csv(out, index=False, float_format="%.6g")

    print(summary(bb).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
