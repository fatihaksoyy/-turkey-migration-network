"""Synthetic data in the data/README.md schema, so the ML pipeline can be
built and tested before the real files arrive (plan v3, C1/C3 skeleton).

Writes to data/fake/ and features/fake/ (both git-ignored):
  data/fake/edges.csv, provinces.csv, nodes.csv, distances.csv
  features/fake/backbone_edges.csv, node_metrics.csv, pair_metrics.csv

The flows follow a gravity law with a persistent pair effect, a 2020
(pandemic) dip and a 2023 earthquake shock (quake provinces send 3-4x more,
mostly out of the region), plus partial return in 2024-25. The numbers are
NOT real; they only have the right shape.

Usage:
  python src/fake_data.py            # 2008-2025
  python src/fake_data.py --years 2018 2025 --no-metrics
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CODES = list(range(1, 82))
# Plan v3: 11 provinces in the official disaster zone (plate codes).
QUAKE = [1, 2, 21, 23, 27, 31, 44, 46, 63, 79, 80]
# Sensitivity group (+6), placeholder codes until Fatih's provinces.csv.
QUAKE_EXT = [12, 13, 24, 38, 56, 62]
BIG = {34: 16.0, 6: 5.8, 35: 4.5, 16: 3.2, 7: 2.7}  # population in millions


def make_provinces(rng):
    lat = rng.uniform(36.0, 42.0, len(CODES))
    lon = rng.uniform(26.0, 44.5, len(CODES))
    return pd.DataFrame({
        "code": CODES,
        "name": [f"IL{c:02d}" for c in CODES],
        "nuts1": [f"TR{(c - 1) % 12 + 1}" for c in CODES],
        "nuts2": [f"TR{(c - 1) % 26 + 10}" for c in CODES],
        "quake_flag": [int(c in QUAKE) for c in CODES],
        "quake_ext_flag": [int(c in QUAKE or c in QUAKE_EXT) for c in CODES],
        "lat": lat, "lon": lon,
    })


def make_distances(prov):
    lat = np.radians(prov["lat"].to_numpy())
    lon = np.radians(prov["lon"].to_numpy())
    rows = []
    for i, s in enumerate(CODES):
        for j, d in enumerate(CODES):
            if s == d:
                continue
            a = (np.sin((lat[j] - lat[i]) / 2) ** 2
                 + np.cos(lat[i]) * np.cos(lat[j]) * np.sin((lon[j] - lon[i]) / 2) ** 2)
            km = 2 * 6371 * np.arcsin(np.sqrt(a)) * 1.25 + 30  # road ~ 1.25x great circle
            rows.append((s, d, round(km)))
    return pd.DataFrame(rows, columns=["src_code", "dst_code", "dist_km"])


def make_nodes(rng, years):
    base = {c: BIG.get(c, rng.lognormal(np.log(0.6), 0.6)) * 1e6 for c in CODES}
    gdp0 = {c: rng.lognormal(np.log(40_000), 0.35) for c in CODES}
    nuts2_u = {c: rng.uniform(7, 16) for c in CODES}
    rows = []
    for y in years:
        t = y - years[0]
        for c in CODES:
            shock = 0.93 if (c in QUAKE and y >= 2023) else 1.0
            gdp = gdp0[c] * 1.12 ** t
            rows.append({
                "year": y, "code": c,
                "population": round(base[c] * (1.012 ** t) * shock),
                # GDP published up to 2024: later years are carried forward
                "gdp_pc": round(gdp if y <= 2024 else gdp0[c] * 1.12 ** (2024 - years[0])),
                "gdp_imputed": int(y > 2024),
                "unemployment": round(nuts2_u[c] + rng.normal(0, 1.0), 1),
            })
    return pd.DataFrame(rows)


def make_edges(rng, years, nodes, dist):
    pair_eff = rng.normal(0, 0.6, (81, 81))
    d = dist.set_index(["src_code", "dst_code"])["dist_km"]
    D = np.ones((81, 81))
    for (s, t), km in d.items():
        D[s - 1, t - 1] = km
    quake = np.array([c in QUAKE for c in CODES])
    rows = []
    year_eff = 0.0
    for y in years:
        year_eff = 0.8 * year_eff + rng.normal(0, 0.05)
        p = nodes[nodes["year"] == y].set_index("code")["population"].reindex(CODES).to_numpy()
        lam = 9e-5 * np.outer(p, p) ** 0.85 / D ** 1.4
        lam *= np.exp(pair_eff + year_eff + rng.normal(0, 0.15, (81, 81)))
        if y == 2020:
            lam *= 0.85
        if y == 2023:  # out of the quake zone, mostly to outside the region
            out = np.outer(quake, ~quake)
            lam[out] *= 3.5
            lam[np.outer(quake, quake)] *= 1.6
        if y in (2024, 2025):  # partial return
            lam[np.outer(~quake, quake)] *= 1.3 if y == 2024 else 1.5
            lam[np.outer(quake, ~quake)] *= 1.4 if y == 2024 else 1.1
        flow = rng.poisson(lam)
        for i, s in enumerate(CODES):
            for j, t in enumerate(CODES):
                if s != t:
                    rows.append((y, s, t, int(flow[i, j])))
    return pd.DataFrame(rows, columns=["year", "src_code", "dst_code", "flow"])


def make_metrics(edges, out_dir):
    """Run Ömer's real backbone + metrics code on the fake edges."""
    from backbone import disparity_filter
    from metrics import add_communities, node_metrics_year, pair_metrics_year

    bb = disparity_filter(edges, 0.05)
    bb.to_csv(out_dir / "backbone_edges.csv", index=False, float_format="%.6g")
    nodes, pairs = [], []
    for y in sorted(edges["year"].unique()):
        e_y, b_y = edges[edges["year"] == y], bb[bb["year"] == y]
        nodes.append(node_metrics_year(y, e_y, b_y))
        pairs.append(pair_metrics_year(y, e_y, b_y))
        print("  metrics", y, flush=True)
    node, pair = add_communities(pd.concat(nodes), pd.concat(pairs), out_dir / "communities.csv")
    node.to_csv(out_dir / "node_metrics.csv", index=False, float_format="%.6g")
    pair.to_csv(out_dir / "pair_metrics.csv", index=False, float_format="%.6g")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs=2, type=int, default=[2008, 2025])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-metrics", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    years = list(range(args.years[0], args.years[1] + 1))
    data_dir, feat_dir = ROOT / "data" / "fake", ROOT / "features" / "fake"
    data_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)

    prov = make_provinces(rng)
    dist = make_distances(prov)
    nodes = make_nodes(rng, years)
    edges = make_edges(rng, years, nodes, dist)
    prov.to_csv(data_dir / "provinces.csv", index=False)
    dist.to_csv(data_dir / "distances.csv", index=False)
    nodes.to_csv(data_dir / "nodes.csv", index=False)
    edges.to_csv(data_dir / "edges.csv", index=False)
    print("fake data:", len(edges), "edges,", edges.groupby("year")["flow"].sum().round(-3).to_dict())

    if not args.no_metrics:
        make_metrics(edges, feat_dir)
    print("->", data_dir, feat_dir)


if __name__ == "__main__":
    main()
