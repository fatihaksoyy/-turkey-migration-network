"""C1 - feature table for flow prediction (one row per year x ordered pair).

A row for year t predicts the flow src -> dst in year t. Every feature comes
from year t-1 or earlier (no leakage): node attributes, network metrics and
lagged flows are all joined with year = t-1 (lag2 with t-2).

Targets
  y_log    = log1p(w_t)                      (naive, M0-M3)
  y_change = log1p(w_t) - log1p(w_{t-1})     (M4)

Feature groups (FEATURE_SETS below)
  gravity : populations, distance, relative GDP per capita, unemployment, shock flag

Node attributes (data/README.md, Fatih's notes)
  gdp_pc is in current TL, so inflation alone multiplies it several times
  between the training and the test years (Adana 2021: 59,850 TL, 2025:
  488,175 TL). Trees cannot extrapolate, so the raw value would put every
  test-year province above the training range. We use the log ratio to the
  population-weighted Turkey average of the same year instead:
      log_gdprel = log(gdp_pc / sum(gdp_pc * pop) / sum(pop))
  unemployment (NUTS-2) starts in 2014; 2008-2013 are copies of 2014. They
  are set to NaN and flagged with unemp_missing = 1 (XGB handles NaN, RF and
  PPML get the training median, and the flag lets them tell the two apart).
  network : node metrics of src and dst + pair metrics, all from the t-1 graph
  lag     : log1p of w_{t-1}, w_{t-2} and the reverse flow w_{t-1}(dst->src)

Inputs  : <data-dir>/edges, nodes, distances, provinces
          <features-dir>/node_metrics, pair_metrics   (optional: NaN if absent)
Output  : <features-dir>/ml_table.csv

Usage:
  python src/features.py --data-dir data/fake --features-dir features/fake
  python src/features.py                       # real files in data/ features/
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["year", "src_code", "dst_code"]

# t-1 was a shock year -> the lagged features are unusual (plan v3: 2021, 2024)
SHOCK_YEARS = {2020, 2023}
# first year with real (non-copied) unemployment data
UNEMP_FIRST_YEAR = 2014

NODE_METRICS = ["in_str", "out_str", "net_mig", "pagerank", "betweenness", "closeness",
                "in_deg_bb", "out_deg_bb", "clustering_bb"]
PAIR_METRICS = ["in_backbone", "cosine_sim", "reciprocity", "same_comm"]

GRAVITY = ["log_pop_src", "log_pop_dst", "log_dist", "adjacent",
           "log_gdprel_src", "log_gdprel_dst", "unemp_src", "unemp_dst", "unemp_missing",
           "prev_shock"]
NETWORK = ([f"{s}_{m}" for s in ("src", "dst") for m in NODE_METRICS]
           + ["same_comm_leiden"] + [m for m in PAIR_METRICS if m != "same_comm"])
LAG = ["lag1_log", "lag2_log", "lag1_rev_log"]

# Plan v3, C4. M1 vs M0 and M4 vs M0 measure what the network adds without
# any lagged flow; M3 vs M2 measures it on top of the lagged flow.
FEATURE_SETS = {
    "M0": GRAVITY,
    "M1": GRAVITY + NETWORK,
    "M2": GRAVITY + LAG,
    "M3": GRAVITY + NETWORK + LAG,
    "M4": GRAVITY + NETWORK,   # same inputs as M1, target = y_change
}
TARGET = {"M0": "y_log", "M1": "y_log", "M2": "y_log", "M3": "y_log", "M4": "y_change"}


def _read(path: Path, required=True):
    if path.exists():
        return pd.read_csv(path)
    if required:
        raise FileNotFoundError(path)
    print(f"  (missing {path.name}: those columns stay NaN)")
    return None


def _shift(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Values of year t-k, keyed by the target year t."""
    out = df.copy()
    out["year"] = out["year"] + k
    return out


def build_table(edges, nodes, distances, provinces=None, node_metrics=None, pair_metrics=None):
    edges = edges[KEY + ["flow"]].copy()
    years = sorted(edges["year"].unique())
    tab = edges[edges["year"] > years[0]].copy()  # t-1 must exist
    tab["y_log"] = np.log1p(tab["flow"])

    # --- lagged flows -------------------------------------------------------
    lag = edges.rename(columns={"flow": "lag1"})
    tab = tab.merge(_shift(lag, 1), on=KEY, how="left")
    tab = tab.merge(_shift(lag.rename(columns={"lag1": "lag2"}), 2), on=KEY, how="left")
    rev = lag.rename(columns={"src_code": "dst_code", "dst_code": "src_code", "lag1": "lag1_rev"})
    tab = tab.merge(_shift(rev, 1), on=KEY, how="left")
    tab["lag1_log"] = np.log1p(tab["lag1"])
    tab["lag2_log"] = np.log1p(tab["lag2"])           # NaN in the first target year
    tab["lag1_rev_log"] = np.log1p(tab["lag1_rev"])
    tab["y_change"] = tab["y_log"] - tab["lag1_log"]

    # --- gravity (node attributes of t-1) -----------------------------------
    nd = nodes[["year", "code", "population", "gdp_pc", "unemployment"]].copy()
    nd["log_pop"] = np.log(nd["population"])
    tr_avg = ((nd["gdp_pc"] * nd["population"]).groupby(nd["year"]).sum()
              / nd["population"].groupby(nd["year"]).sum())
    nd["log_gdprel"] = np.log(nd["gdp_pc"] / nd["year"].map(tr_avg))
    nd.loc[nd["year"] < UNEMP_FIRST_YEAR, "unemployment"] = np.nan
    nd = _shift(nd[["year", "code", "log_pop", "log_gdprel", "unemployment"]], 1)
    for side in ("src", "dst"):
        tab = tab.merge(
            nd.rename(columns={"code": f"{side}_code", "log_pop": f"log_pop_{side}",
                               "log_gdprel": f"log_gdprel_{side}", "unemployment": f"unemp_{side}"}),
            on=["year", f"{side}_code"], how="left")

    dcols = ["src_code", "dst_code", "dist_km"] + (["adjacent"] if "adjacent" in distances else [])
    tab = tab.merge(distances[dcols], on=["src_code", "dst_code"], how="left")
    tab["log_dist"] = np.log(tab["dist_km"])
    if "adjacent" not in tab:
        tab["adjacent"] = np.nan  # Fatih's distances.csv may add it later
    tab["unemp_missing"] = tab["unemp_src"].isna().astype(int)
    tab["prev_shock"] = tab["year"].sub(1).isin(SHOCK_YEARS).astype(int)

    # --- network metrics of the t-1 graph -----------------------------------
    if node_metrics is not None:
        nm = node_metrics.copy()
        for c in ("in_str", "out_str"):
            nm[c] = np.log1p(nm[c])
        nm["net_mig"] = np.sign(nm["net_mig"]) * np.log1p(nm["net_mig"].abs())
        nm = _shift(nm[["year", "code"] + NODE_METRICS + ["comm_leiden"]], 1)
        for side in ("src", "dst"):
            ren = {m: f"{side}_{m}" for m in NODE_METRICS + ["comm_leiden"]}
            ren["code"] = f"{side}_code"
            tab = tab.merge(nm.rename(columns=ren), on=["year", f"{side}_code"], how="left")
        tab["same_comm_leiden"] = np.where(
            tab["src_comm_leiden"].isna() | tab["dst_comm_leiden"].isna(), np.nan,
            (tab["src_comm_leiden"] == tab["dst_comm_leiden"]).astype(float))
        tab = tab.drop(columns=["src_comm_leiden", "dst_comm_leiden"])
    else:
        for c in NETWORK:
            tab[c] = np.nan
    if pair_metrics is not None:
        pm = _shift(pair_metrics[KEY + [m for m in PAIR_METRICS if m != "same_comm"]], 1)
        tab = tab.merge(pm, on=KEY, how="left")
    for c in NETWORK:
        if c not in tab:
            tab[c] = np.nan

    # quake flags are for analysis/grouping only (C5, C6), not model inputs
    if provinces is not None:
        q = provinces[["code", "quake_flag"]]
        tab = tab.merge(q.rename(columns={"code": "src_code", "quake_flag": "quake_src"}),
                        on="src_code", how="left")
        tab = tab.merge(q.rename(columns={"code": "dst_code", "quake_flag": "quake_dst"}),
                        on="dst_code", how="left")

    keep = (KEY + ["flow", "y_log", "y_change"] + GRAVITY + NETWORK + LAG
            + [c for c in ("quake_src", "quake_dst") if c in tab])
    return tab[keep].sort_values(KEY).reset_index(drop=True)


def check_no_leakage(edges, table):
    """lag1_log must equal log1p of the previous year's flow, never this year's."""
    prev = _shift(edges[KEY + ["flow"]], 1).rename(columns={"flow": "prev"})
    m = table[KEY + ["lag1_log", "y_log"]].merge(prev, on=KEY, how="left")
    assert np.allclose(m["lag1_log"], np.log1p(m["prev"]), equal_nan=True), "lag1 is not t-1"
    assert table.groupby("year").size().nunique() == 1, "years have different pair counts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=ROOT / "data", type=Path)
    ap.add_argument("--features-dir", default=ROOT / "features", type=Path)
    ap.add_argument("--suffix", default="", help='e.g. "_sample" for *_sample.csv files')
    args = ap.parse_args()
    s = args.suffix

    edges = _read(args.data_dir / f"edges{s}.csv")
    table = build_table(
        edges,
        _read(args.data_dir / f"nodes{s}.csv"),
        _read(args.data_dir / f"distances{s}.csv"),
        _read(args.data_dir / f"provinces{s}.csv", required=False),
        _read(args.features_dir / f"node_metrics{s}.csv", required=False),
        _read(args.features_dir / f"pair_metrics{s}.csv", required=False),
    )
    check_no_leakage(edges, table)
    out = args.features_dir / f"ml_table{s}.csv"
    table.to_csv(out, index=False, float_format="%.6g")
    print(f"{len(table)} rows x {table.shape[1]} cols, years "
          f"{table.year.min()}-{table.year.max()} -> {out}")


if __name__ == "__main__":
    main()
