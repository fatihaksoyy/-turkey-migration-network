"""C5 - excess migration in 2023 (earthquake year) and the excess migration network.

Expected flow = the "no-earthquake" forecast of a model trained on years up to
2022 (predictions.csv, split = shock2023; models without lagged flow: M1, M4).
Excess = observed - expected, for every ordered pair of provinces
(observed minus expected migration, as in Paglino 2024).

Steps
  1. expected flow on the raw scale: y_pred_flow (R4's calibrated column) if
     present, else expm1(y_pred_log)
  2. group calibration: models still miss group totals in normal years, so the
     expected flow of each group is scaled by observed / expected in 2021-22
     (--no-group-cal to switch off). Same idea as err_vs_val in C6.
  3. interval: log residuals log1p(obs) - log1p(exp) of the validation years
     (2021-22), in 5 bins by expected size; their 2.5 % and 97.5 % quantiles
     give a 95 % band around each 2023 expectation (--alpha)
  4. a pair is significant if the observed flow is outside the band;
     the excess migration network keeps significant positive pairs

Groups by the earthquake zone (provinces.csv quake_flag, 11; --ext 17):
  cikis = zone -> outside, donus = outside -> zone,
  bolge_ici = zone -> zone, diger = outside -> outside

Inputs : results/predictions.csv (R4), data/provinces.csv (R1)
Outputs: <out-dir>/c5_excess_edges.csv    all pairs, all models (2023)
         <out-dir>/c5_excess_network.csv  significant positive pairs of the
                                          main model  -> Ramazan (map, 17 Dec)
         <out-dir>/c5_summary_by_group.csv
         <out-dir>/c5_provinces.csv       excess in / out / net per province
         <out-dir>/c5_destinations.csv    where the excess from the zone went,
                                          vs. where the zone's migrants went in 2022
         <fig-dir>/c5_group_totals.png, c5_destinations.png, c5_quake_provinces.png

Usage:
  python src/excess_migration.py --predictions results/fake/predictions.csv \
      --provinces data/fake/provinces.csv --out-dir results/fake --fig-dir figures/fake
  python src/excess_migration.py           # real files
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from error_analysis import AXIS, GRID, INK, INK2, add_pred_flow, pick_algo  # noqa: E402

GROUPS = {"cikis": "Bölgeden çıkış", "donus": "Bölgeye dönüş",
          "bolge_ici": "Bölge içi", "diger": "Diğer"}
SHOCK_YEAR, N_BINS = 2023, 5
BLUE, ORANGE = "#257de0", "#f47230"   # dataviz palette slots 1-2 (validated)


# ---------------------------------------------------------------- tables ---
def add_groups(df: pd.DataFrame, provinces: pd.DataFrame, flag="quake_flag") -> pd.DataFrame:
    zone = set(provinces.loc[provinces[flag] == 1, "code"])
    s, d = df["src_code"].isin(zone), df["dst_code"].isin(zone)
    out = df.copy()
    out["group"] = np.select([s & ~d, ~s & d, s & d], ["cikis", "donus", "bolge_ici"], "diger")
    return out


def prepare(pred, provinces, models, flag="quake_flag"):
    """Rows of the chosen models for val years and 2023, with obs / exp flows."""
    df = pred[pred["model_id"].isin(models) & pred["split"].isin(["val", "shock2023"])]
    df = add_groups(add_pred_flow(df), provinces, flag)
    df["obs"] = np.expm1(df["y_true_log"]).round()
    df["exp"] = df["pred_flow"]
    return df


def group_calibrate(df: pd.DataFrame) -> pd.DataFrame:
    """exp *= observed / expected of the same model and group in 2021-22."""
    val = df[df["split"] == "val"].groupby(["model_id", "group"])[["obs", "exp"]].sum()
    factor = (val["obs"] / val["exp"]).rename("cal_factor")
    out = df.join(factor, on=["model_id", "group"])
    out["exp"] = out["exp"] * out["cal_factor"]
    return out


def add_interval(df: pd.DataFrame, alpha=0.05) -> pd.DataFrame:
    """95 % band from validation-year log residuals, binned by expected size."""
    out = []
    for m, g in df.groupby("model_id"):
        g = g.copy()
        g["lexp"] = np.log1p(g["exp"])
        g["res"] = np.log1p(g["obs"]) - g["lexp"]
        val = g[g["split"] == "val"]
        edges = np.quantile(val["lexp"], np.linspace(0, 1, N_BINS + 1)[1:-1])
        g["bin"] = np.digitize(g["lexp"], edges)
        q = val.assign(bin=g.loc[val.index, "bin"]).groupby("bin")["res"].quantile(
            [alpha / 2, 1 - alpha / 2]).unstack()
        g["lo"] = np.expm1(g["lexp"] + g["bin"].map(q[alpha / 2])).clip(lower=0)
        g["hi"] = np.expm1(g["lexp"] + g["bin"].map(q[1 - alpha / 2]))
        out.append(g)
    out = pd.concat(out)
    out["direction"] = np.select([out["obs"] > out["hi"], out["obs"] < out["lo"]], [1, -1], 0)
    out["excess"] = out["obs"] - out["exp"]
    out["excess_beyond"] = np.select([out["direction"] == 1, out["direction"] == -1],
                                     [out["obs"] - out["hi"], out["obs"] - out["lo"]], 0.0)
    return out


def val_rmse(df: pd.DataFrame) -> pd.Series:
    v = df[df["split"] == "val"]
    return (v["y_pred_log"] - v["y_true_log"]).pow(2).groupby(v["model_id"]).mean().pow(0.5)


def summary_by_group(e: pd.DataFrame) -> pd.DataFrame:
    g = e.groupby(["model_id", "group"])
    out = pd.DataFrame({
        "n_pairs": g.size(),
        "observed": g["obs"].sum(),
        "expected": g["exp"].sum(),
        "excess": g["excess"].sum(),
        "n_sig_pos": g["direction"].apply(lambda s: (s == 1).sum()),
        "n_sig_neg": g["direction"].apply(lambda s: (s == -1).sum()),
        "excess_sig": e[e["direction"] == 1].groupby(["model_id", "group"])["excess"].sum(),
    }).fillna({"excess_sig": 0})
    out["obs_over_exp"] = out["observed"] / out["expected"]
    out["share_sig"] = (out["n_sig_pos"] + out["n_sig_neg"]) / out["n_pairs"]
    return out.reset_index()


def provinces_table(e: pd.DataFrame, provinces: pd.DataFrame, flag) -> pd.DataFrame:
    out_ = e.groupby(["model_id", "src_code"])[["obs", "exp", "excess"]].sum()
    in_ = e.groupby(["model_id", "dst_code"])[["obs", "exp", "excess"]].sum()
    out_.index.names = in_.index.names = ["model_id", "code"]
    t = out_.add_suffix("_out").join(in_.add_suffix("_in")).reset_index()
    t["net_obs"] = t["obs_in"] - t["obs_out"]
    t["net_exp"] = t["exp_in"] - t["exp_out"]
    t["excess_net"] = t["net_obs"] - t["net_exp"]
    p = provinces.set_index("code")
    t.insert(2, "name", t["code"].map(p["name"]))
    t.insert(3, "zone", t["code"].map(p[flag]))
    return t


def destinations(e: pd.DataFrame, df_all: pd.DataFrame, model: str) -> tuple[pd.DataFrame, float]:
    """Where significant excess from the zone went vs. the zone's 2022 destinations."""
    ex = e[(e["model_id"] == model) & (e["group"] == "cikis") & (e["direction"] == 1)]
    ex = ex.groupby("dst_code")["excess"].sum()
    base = df_all[(df_all["model_id"] == model) & (df_all["year"] == 2022)
                  & (df_all["group"] == "cikis")].groupby("dst_code")["obs"].sum()
    t = pd.DataFrame({"excess_in": ex, "flow_2022": base}).fillna(0)
    t["share_excess"] = t["excess_in"] / t["excess_in"].sum()
    t["share_2022"] = t["flow_2022"] / t["flow_2022"].sum()
    rho = spearmanr(t["share_excess"], t["share_2022"])[0] if len(t) > 2 else np.nan
    return t.sort_values("excess_in", ascending=False).reset_index(), rho


# --------------------------------------------------------------- figures ---
def _style(ax, axis="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    getattr(ax, f"{axis}axis").grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fmt_k(v):
    return f"{v / 1000:+,.0f} bin" if abs(v) >= 1000 else f"{v:+,.0f}"


def plot_group_totals(summ, model, path, note):
    plt = _plt()
    d = summ[summ["model_id"] == model].set_index("group").reindex(list(GROUPS))
    x = np.arange(len(GROUPS))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - 0.2, d["expected"] / 1000, 0.38, color=ORANGE, label="Beklenen (deprem olmasaydı)")
    ax.bar(x + 0.2, d["observed"] / 1000, 0.38, color=BLUE, label="Gözlenen")
    for xi, (o, ex) in enumerate(zip(d["observed"], d["excess"])):
        ax.text(xi + 0.2, o / 1000, f"aşırı: {fmt_k(ex)}", ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.set_xticks(x, list(GROUPS.values()), color=INK)
    ax.set_ylabel("2023 göç, bin kişi", color=INK2)
    _style(ax)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    ax.set_title(f"2023: gözlenen ve beklenen göç ({model}){note}", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_destinations(dest, names, rho, model, path, note, k=15):
    plt = _plt()
    from matplotlib.ticker import PercentFormatter
    d = dest.head(k).iloc[::-1]
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(d) + 1.8))
    ax.barh(y, d["share_excess"], 0.6, color=BLUE, label="Aşırı göçteki payı (2023)")
    ax.scatter(d["share_2022"], y, s=40, color=ORANGE, zorder=3,
               edgecolor="white", linewidth=1.5, label="2022'deki normal payı")
    ax.set_yticks(y, d["dst_code"].map(names), color=INK)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    _style(ax, "x")
    ax.set_xlabel("Deprem bölgesinden çıkan göçün payı", color=INK2)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    ax.set_title(f"Aşırı göç nereye gitti? ({model}, Spearman ρ = {rho:.2f}){note}",
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_quake_provinces(prov, model, path, note):
    plt = _plt()
    d = prov[(prov["model_id"] == model) & (prov["zone"] == 1)].sort_values("excess_net")
    d = d.iloc[::-1]
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(d) + 1.6))
    ax.barh(y, d["excess_net"] / 1000, 0.6, color=BLUE)
    for yi, v in zip(y, d["excess_net"]):
        ax.text(v / 1000, yi, f" {fmt_k(v)} ", va="center", ha="right" if v < 0 else "left",
                fontsize=9, color=INK)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(y, d["name"], color=INK)
    _style(ax, "x")
    ax.set_xlabel("Aşırı net göç, bin kişi (gözlenen net − beklenen net)", color=INK2)
    ax.set_title(f"Deprem illerinin 2023 aşırı net göçü ({model}){note}", color=INK, fontsize=12)
    lo = min(d["excess_net"].min() / 1000 * 1.3, 0)
    ax.set_xlim(lo, max(d["excess_net"].max() / 1000 * 1.3, -lo * 0.1))
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main ---
def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: Turkish letters and rho
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default=ROOT / "results" / "predictions.csv", type=Path)
    ap.add_argument("--provinces", default=ROOT / "data" / "provinces.csv", type=Path)
    ap.add_argument("--out-dir", default=ROOT / "results", type=Path)
    ap.add_argument("--fig-dir", default=ROOT / "figures", type=Path)
    ap.add_argument("--algo", default=None, help="xgb (default if present), rf")
    ap.add_argument("--models", nargs="+", default=["M1", "M4"])
    ap.add_argument("--main-model", default=None, help="default: lowest 2021-22 RMSE")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--no-group-cal", action="store_true")
    ap.add_argument("--ext", action="store_true", help="17-province zone (quake_ext_flag)")
    ap.add_argument("--fake", action="store_true", help="label figures as synthetic data")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    flag = "quake_ext_flag" if args.ext else "quake_flag"
    sfx = "_ext" if args.ext else ""
    note = " (17 il)" if args.ext else ""
    if "fake" in str(args.predictions).lower() or args.fake:
        note += "\nSAHTE VERİ: yalnızca kodu denemek için, sonuç değildir"

    provinces = pd.read_csv(args.provinces)
    pred = pick_algo(pd.read_csv(args.predictions), args.algo)
    df = prepare(pred, provinces, args.models, flag)
    if not args.no_group_cal:
        df = group_calibrate(df)
    df = add_interval(df, args.alpha)
    rmse = val_rmse(df)
    main_model = args.main_model or rmse.idxmin()
    print("2021-22 RMSE (log):", rmse.round(3).to_dict(), "-> ana model:", main_model)

    e = df[df["split"] == "shock2023"].copy()
    names = provinces.set_index("code")["name"]
    e.insert(4, "src", e["src_code"].map(names))
    e.insert(5, "dst", e["dst_code"].map(names))
    cols = ["model_id", "algo", "src_code", "dst_code", "src", "dst", "group", "obs", "exp",
            "lo", "hi", "excess", "excess_beyond", "direction"]
    edges = e[cols].rename(columns={"obs": "observed", "exp": "expected"})
    edges.insert(2, "year", SHOCK_YEAR)
    network = edges[(edges["model_id"] == main_model) & (edges["direction"] == 1)]

    summ = summary_by_group(e)
    prov = provinces_table(e, provinces, flag)
    dest, rho = destinations(e, df, main_model)
    # coverage check: share of 2021-22 pairs inside the band (should be ~1 - alpha)
    v = df[df["split"] == "val"]
    cover = ((v["obs"] >= v["lo"]) & (v["obs"] <= v["hi"])).groupby(v["model_id"]).mean()

    edges.to_csv(args.out_dir / f"c5_excess_edges{sfx}.csv", index=False, float_format="%.1f")
    network.to_csv(args.out_dir / f"c5_excess_network{sfx}.csv", index=False, float_format="%.1f")
    summ.to_csv(args.out_dir / f"c5_summary_by_group{sfx}.csv", index=False, float_format="%.3f")
    prov.to_csv(args.out_dir / f"c5_provinces{sfx}.csv", index=False, float_format="%.1f")
    dest.assign(name=dest["dst_code"].map(names)).to_csv(
        args.out_dir / f"c5_destinations{sfx}.csv", index=False, float_format="%.4f")
    plot_group_totals(summ, main_model, args.fig_dir / f"c5_group_totals{sfx}.png", note)
    plot_destinations(dest, names, rho, main_model, args.fig_dir / f"c5_destinations{sfx}.png", note)
    plot_quake_provinces(prov, main_model, args.fig_dir / f"c5_quake_provinces{sfx}.png", note)

    print("2021-22 bant kapsama (beklenen ~%.0f%%):" % (100 * (1 - args.alpha)),
          (cover * 100).round(1).to_dict())
    show = ["model_id", "group", "observed", "expected", "excess", "obs_over_exp",
            "n_sig_pos", "n_sig_neg", "share_sig"]
    print(summ[show].round(2).to_string(index=False))
    print(f"aşırı göç ağı ({main_model}): {len(network)} kenar, "
          f"{network['excess'].sum():,.0f} kişi; hedef payları ile 2022 payları Spearman ρ = {rho:.2f}")
    print("->", args.out_dir, args.fig_dir)


if __name__ == "__main__":
    main()
