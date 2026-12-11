"""Observed migration of the earthquake zone, 2008-2025 (descriptive part of C5/C6).

No model here: only the observed TÜİK flows (edges.csv). It gives the
"observed" side of the earthquake section (7.9.1): how much left and returned
each year, how 2023 compares with the years before, where people went in 2023,
and which zone provinces had positive net migration afterwards.

Prior average = mean of 2008-2019 and 2021-2022. 2020 (pandemic year, low
mobility) is left out, as agreed in the group.

Groups (same as C5): cikis = zone -> outside, donus = outside -> zone,
bolge_ici = zone -> zone, diger = outside -> outside.

Inputs : data/edges.csv, data/provinces.csv (R1)
Outputs: <out-dir>/obs_groups_by_year.csv     flow per group and year, zone net
         <out-dir>/obs_provinces.csv          zone provinces: net per year, prior
                                              average, 2023 outflow / prior, return
                                              inflow 2024-25 / prior
         <out-dir>/obs_destinations.csv       destinations of the zone's outflow,
                                              2022 vs 2023
         <fig-dir>/obs_zone_flows.png         leaving / returning, 2008-2025

Usage:
  python src/quake_observed.py             # 11 provinces
  python src/quake_observed.py --ext       # 17 provinces
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from error_analysis import AXIS, GRID, INK, INK2  # noqa: E402
from excess_migration import BLUE, ORANGE, _plt, _style, add_groups  # noqa: E402

SHOCK_YEAR, PANDEMIC_YEAR = 2023, 2020


def prior_years(years) -> list[int]:
    return [y for y in years if y < SHOCK_YEAR and y != PANDEMIC_YEAR]


# ---------------------------------------------------------------- tables ---
def groups_by_year(edges: pd.DataFrame) -> pd.DataFrame:
    t = edges.pivot_table(index="year", columns="group", values="flow", aggfunc="sum")
    t = t.reindex(columns=["cikis", "donus", "bolge_ici", "diger"]).fillna(0).astype(int)
    t["zone_net"] = t["donus"] - t["cikis"]
    return t


def provinces_table(edges: pd.DataFrame, provinces: pd.DataFrame, flag: str) -> pd.DataFrame:
    zone = provinces.loc[provinces[flag] == 1, "code"].tolist()
    inn = edges.groupby(["dst_code", "year"])["flow"].sum().unstack()
    out = edges.groupby(["src_code", "year"])["flow"].sum().unstack()
    net = (inn - out).loc[zone]
    leave = edges[edges["group"] == "cikis"].groupby(["src_code", "year"])["flow"].sum().unstack()
    ret = edges[edges["group"] == "donus"].groupby(["dst_code", "year"])["flow"].sum().unstack()
    prior = prior_years(net.columns)
    res = pd.DataFrame(index=pd.Index(zone, name="code"))
    res["name"] = provinces.set_index("code").loc[zone, "name"]
    res["net_prior_avg"] = net[prior].mean(axis=1).round().astype(int)
    for y in [y for y in net.columns if y >= SHOCK_YEAR - 1]:
        res[f"net_{y}"] = net[y].astype(int)
    res["leave_2023_vs_prior"] = (leave[SHOCK_YEAR] / leave[prior].mean(axis=1)).round(2)
    for y in [y for y in ret.columns if y > SHOCK_YEAR]:
        res[f"return_{y}_vs_prior"] = (ret[y] / ret[prior].mean(axis=1)).round(2)
    return res.sort_values(f"net_{SHOCK_YEAR}").reset_index()


def destinations(edges: pd.DataFrame, provinces: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Where the zone's outflow went in 2022 and 2023, and how stable the ranking is."""
    d = (edges[edges["group"] == "cikis"]
         .pivot_table(index="dst_code", columns="year", values="flow", aggfunc="sum"))
    y0, y1 = SHOCK_YEAR - 1, SHOCK_YEAR
    res = pd.DataFrame({"flow_2022": d[y0], "flow_2023": d[y1]})
    res["share_2022"] = res["flow_2022"] / res["flow_2022"].sum()
    res["share_2023"] = res["flow_2023"] / res["flow_2023"].sum()
    res["ratio_2023_2022"] = (res["flow_2023"] / res["flow_2022"]).round(2)
    res["name"] = provinces.set_index("code").loc[res.index, "name"]
    rho_shock = spearmanr(d[y0], d[y1]).statistic
    rho_normal = spearmanr(d[y0 - 1], d[y0]).statistic          # 2021 vs 2022, for reference
    res = res.reset_index().rename(columns={"dst_code": "code"})
    return res.sort_values("flow_2023", ascending=False), rho_shock, rho_normal


# ----------------------------------------------------------------- plots ---
def plot_zone_flows(t: pd.DataFrame, n_zone: int, path: Path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    years = t.index.to_numpy()
    for col, color, label, va in [("cikis", BLUE, "Leaving the zone", "bottom"),
                                  ("donus", ORANGE, "Moving into the zone", "top")]:
        ax.plot(years, t[col] / 1000, color=color, linewidth=2, marker="o", markersize=3.5)
        ax.annotate(label, (years[-1], t[col].iloc[-1] / 1000), xytext=(6, 4 if va == "bottom" else -4),
                    textcoords="offset points", color=color, va=va, fontsize=9.5)
    peak = t.loc[SHOCK_YEAR, "cikis"] / 1000
    ax.annotate(f"{peak:,.0f} thousand", (SHOCK_YEAR, peak), xytext=(-8, 0),
                textcoords="offset points", ha="right", va="center", color=INK, fontsize=9)
    ax.axvline(SHOCK_YEAR, color=AXIS, linewidth=1, linestyle="--", zorder=0)
    ax.set_xticks(years[::2] if years[0] % 2 == 0 else years[1::2])
    ax.set_xlim(years[0] - 0.5, years[-1] + 3.2)
    ax.set_ylim(0, None)
    ax.set_ylabel("People per year (thousands)", color=INK2)
    ax.set_title(f"Migration between the earthquake zone ({n_zone} provinces) and the rest of "
                 "Türkiye", color=INK, fontsize=11.5, loc="left")
    _style(ax)
    fig.text(0.01, 0.01, "Source: TÜİK, Internal Migration Statistics.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--edges", default=ROOT / "data/edges.csv", type=Path)
    ap.add_argument("--provinces", default=ROOT / "data/provinces.csv", type=Path)
    ap.add_argument("--out-dir", default=ROOT / "results", type=Path)
    ap.add_argument("--fig-dir", default=ROOT / "figures", type=Path)
    ap.add_argument("--ext", action="store_true", help="17-province zone (quake_ext_flag)")
    a = ap.parse_args()

    flag, sfx = ("quake_ext_flag", "_ext") if a.ext else ("quake_flag", "")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.fig_dir.mkdir(parents=True, exist_ok=True)
    provinces = pd.read_csv(a.provinces)
    edges = add_groups(pd.read_csv(a.edges), provinces, flag)
    n_zone = int((provinces[flag] == 1).sum())

    t = groups_by_year(edges)
    prior = t.loc[prior_years(t.index)].mean()
    t.to_csv(a.out_dir / f"obs_groups_by_year{sfx}.csv")
    prov = provinces_table(edges, provinces, flag)
    prov.to_csv(a.out_dir / f"obs_provinces{sfx}.csv", index=False)
    dest, rho_shock, rho_normal = destinations(edges, provinces)
    dest.to_csv(a.out_dir / f"obs_destinations{sfx}.csv", index=False)
    plot_zone_flows(t, n_zone, a.fig_dir / f"obs_zone_flows{sfx}.png")

    print(f"Zone: {n_zone} provinces. Prior average (2008-19, 2021-22):")
    for g in ["cikis", "donus", "bolge_ici", "zone_net"]:
        ratios = "  ".join(f"{y}: x{t.loc[y, g] / prior[g]:.2f}" for y in t.index if y >= 2022)
        print(f"  {g:10s} {prior[g]:>10,.0f}   {ratios}")
    print(f"Destinations of zone outflow, Spearman 2022 vs 2023: {rho_shock:.2f} "
          f"(2021 vs 2022: {rho_normal:.2f})")
    print(prov.to_string(index=False))


if __name__ == "__main__":
    main()
