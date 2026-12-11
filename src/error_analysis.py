"""C6 - test-year error analysis (2024-25), the instructor's 3rd requirement:
does the model miss the post-earthquake return migration?

Every test pair is put in one of three groups by the earthquake zone
(provinces.csv quake_flag, 11 provinces; --ext uses quake_ext_flag, 17):
  cikis : zone -> outside   (leaving the zone)
  donus : outside -> zone   (returning to the zone)
  diger : everything else   (incl. zone -> zone)

For every model, algo, year and group:
  bias_log   mean(y_pred_log - y_true_log)       < 0 means under-predicted
  mae_log, rmse_log, under_share (share of pairs under-predicted)
  obs_total, pred_total   sum of flows on the raw scale (expm1)
  total_err  pred_total / obs_total - 1           -0.20 = 20 % too low
  err_vs_val total_err relative to the same model+group in 2021-22
The validation years 2021-22 (split = val, pooled as "2021-22") are the
normal-year reference: a test-year error only matters if it is larger than
the error the same model makes in normal years. This matters because a
model fit on log1p under-predicts raw totals even in normal years
(retransformation bias), so a raw total_err alone overstates "too low".

Hypotheses (plan v3):
  H1  return flows (donus) are under-predicted in 2024-25
  H2  2024 (t-1 = 2023) is worse than 2025: the lagged features carry the shock
  H3  lagged models (M2, M3) over-predict leaving in 2024 more than
      the no-lag models (M1, M4)

Inputs : results/predictions.csv (Ayşe Nur, R4), data/provinces.csv (Fatih, R1)
Outputs: <out-dir>/c6_errors_by_group.csv    one row per model/algo/year/group
         <out-dir>/c6_return_by_province.csv observed vs predicted inflow to
                                             each zone province from outside
         <out-dir>/c6_top_pairs.csv          largest raw misses in cikis/donus
         <out-dir>/c6_contrasts.csv          2024 vs 2025 (t-1 = 2023 effect) and
                                             M2/M3 vs M1/M4 (lag vs no lag)
         <fig-dir>/c6_total_error_by_group.png
         <fig-dir>/c6_return_by_province.png

Usage:
  python src/error_analysis.py --predictions results/fake/predictions.csv \
      --provinces data/fake/provinces.csv --out-dir results/fake --fig-dir figures/fake
  python src/error_analysis.py            # real files
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

GROUPS = {"cikis": "Bölgeden çıkış", "donus": "Bölgeye dönüş", "diger": "Diğer"}
MODELS = ["naive", "M0", "M1", "M2", "M3", "M4"]
LAGGED, NO_LAG = ["M2", "M3"], ["M1", "M4"]
VAL_LABEL = "2021-22"

# dataviz reference palette, categorical slots 1-6 in fixed order (validated)
COLORS = dict(zip(MODELS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---------------------------------------------------------------- tables ---
def add_groups(pred: pd.DataFrame, provinces: pd.DataFrame, flag="quake_flag") -> pd.DataFrame:
    zone = set(provinces.loc[provinces[flag] == 1, "code"])
    src, dst = pred["src_code"].isin(zone), pred["dst_code"].isin(zone)
    out = pred.copy()
    out["group"] = np.select([src & ~dst, ~src & dst], ["cikis", "donus"], "diger")
    return out


def pick_algo(pred: pd.DataFrame, algo: str | None) -> pd.DataFrame:
    """One algorithm per model (xgb by default), plus naive."""
    algos = set(pred["algo"]) - {"naive"}
    if algo is None:
        algo = "xgb" if "xgb" in algos else sorted(algos)[0]
    if algo not in algos:
        raise SystemExit(f"algo {algo!r} not in predictions ({sorted(algos)})")
    keep = (pred["algo"] == algo) | (pred["model_id"] == "naive")
    print(f"algo: {algo}")
    return pred[keep]


def add_pred_flow(pred: pd.DataFrame) -> pd.DataFrame:
    """Predicted flow on the raw scale, as column pred_flow.

    Uses R4's calibrated y_pred_flow when predictions.csv has it (model-level
    retransformation correction); otherwise expm1(y_pred_log), clipped at 0.
    err_vs_val does not depend on this choice: a per-model factor cancels out."""
    out = pred.copy()
    raw = np.clip(np.expm1(out["y_pred_log"]), 0, None)
    out["pred_flow"] = out["y_pred_flow"].fillna(raw) if "y_pred_flow" in out else raw
    return out


def period(df: pd.DataFrame) -> pd.Series:
    """test years keep their year; val years are pooled as the reference."""
    return np.where(df["split"] == "val", VAL_LABEL, df["year"].astype(str))


def summarise(g: pd.DataFrame) -> pd.Series:
    err = g["y_pred_log"] - g["y_true_log"]
    obs = np.expm1(g["y_true_log"]).sum()
    prd = g["pred_flow"].sum()
    return pd.Series({
        "n": len(g),
        "bias_log": err.mean(),
        "mae_log": err.abs().mean(),
        "rmse_log": np.sqrt((err ** 2).mean()),
        "under_share": (err < 0).mean(),
        "obs_total": obs,
        "pred_total": prd,
        "total_err": prd / obs - 1 if obs > 0 else np.nan,
    })


def errors_by_group(pred: pd.DataFrame) -> pd.DataFrame:
    df = pred[pred["split"].isin(["val", "test"])].copy()
    df["period"] = period(df)
    keys = ["model_id", "algo", "period", "group"]
    out = df.groupby(keys)[["y_true_log", "y_pred_log", "pred_flow"]].apply(summarise).reset_index()
    # Models fit on log1p under-predict raw totals even in normal years
    # (retransformation bias), so a raw total_err is compared with the same
    # model+group in 2021-22: err_vs_val = (1 + total_err) / (1 + val_err) - 1.
    ref = out[out["period"] == VAL_LABEL].set_index(["model_id", "algo", "group"])["total_err"]
    val_err = pd.Series(list(zip(out["model_id"], out["algo"], out["group"]))).map(ref).to_numpy()
    out["err_vs_val"] = (1 + out["total_err"]) / (1 + val_err) - 1
    out["model_id"] = pd.Categorical(out["model_id"], [m for m in MODELS if m in set(out.model_id)])
    out["group"] = pd.Categorical(out["group"], list(GROUPS))
    return out.sort_values(keys).reset_index(drop=True)


def contrasts(tab: pd.DataFrame) -> pd.DataFrame:
    """The two comparisons the plan asks for, on err_vs_val, per group:
      t-1 = 2023 effect : error in 2024 (lag year 2023) minus error in 2025
      lag vs no lag     : mean of M2, M3 minus mean of M1, M4, per test year
    Positive = the first side predicts higher."""
    t = tab.set_index(["model_id", "period", "group"])["err_vs_val"]
    years = sorted(p for p in tab["period"].unique() if p != VAL_LABEL)
    models = [m for m in MODELS if m in set(tab["model_id"])]
    rows = []
    for g in GROUPS:
        if len(years) >= 2:
            for m in models:
                a, b = t.get((m, years[0], g), np.nan), t.get((m, years[1], g), np.nan)
                rows.append({"contrast": f"{years[0]}-{years[1]}", "group": g, "model_id": m,
                             "first": a, "second": b, "diff": a - b})
        if set(LAGGED + NO_LAG) <= set(models):
            for y in years:
                a = np.mean([t.get((m, y, g), np.nan) for m in LAGGED])
                b = np.mean([t.get((m, y, g), np.nan) for m in NO_LAG])
                rows.append({"contrast": f"lag-nolag {y}", "group": g, "model_id": "M2M3-M1M4",
                             "first": a, "second": b, "diff": a - b})
    return pd.DataFrame(rows)


def return_by_province(pred: pd.DataFrame, provinces: pd.DataFrame) -> pd.DataFrame:
    """Inflow to each zone province from outside the zone (the return flow),
    test years plus the pooled 2021-22 reference; err_vs_val as in errors_by_group."""
    df = pred[pred["split"].isin(["val", "test"]) & (pred["group"] == "donus")].copy()
    df["period"] = period(df)
    df["obs"] = np.expm1(df["y_true_log"])
    df["pred"] = df["pred_flow"]
    keys = ["model_id", "algo", "period", "dst_code"]
    out = df.groupby(keys)[["obs", "pred"]].sum().reset_index()
    out["total_err"] = out["pred"] / out["obs"] - 1
    ref = out[out["period"] == VAL_LABEL].set_index(["model_id", "algo", "dst_code"])["total_err"]
    val_err = pd.Series(list(zip(out["model_id"], out["algo"], out["dst_code"]))).map(ref).to_numpy()
    out["err_vs_val"] = (1 + out["total_err"]) / (1 + val_err) - 1
    names = provinces.set_index("code")["name"]
    out.insert(4, "name", out["dst_code"].map(names))
    return out


def top_pairs(pred: pd.DataFrame, provinces: pd.DataFrame, k=10) -> pd.DataFrame:
    """Largest raw misses (pred - obs) per model, year and zone group."""
    df = pred[(pred["split"] == "test") & pred["group"].isin(["cikis", "donus"])].copy()
    df["obs"] = np.expm1(df["y_true_log"]).round()
    df["pred"] = df["pred_flow"].round()
    df["miss"] = df["pred"] - df["obs"]
    df["abs_miss"] = df["miss"].abs()
    names = provinces.set_index("code")["name"]
    df["src"], df["dst"] = df["src_code"].map(names), df["dst_code"].map(names)
    cols = ["model_id", "algo", "year", "group", "src", "dst", "obs", "pred", "miss"]
    return (df.sort_values("abs_miss", ascending=False)
              .groupby(["model_id", "year", "group"], observed=True).head(k)
              .sort_values(["model_id", "year", "group", "abs_miss"],
                           ascending=[True, True, True, False])[cols])


# --------------------------------------------------------------- figures ---
def _style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_total_error(tab: pd.DataFrame, path: Path, title_note=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    periods = sorted(p for p in tab["period"].unique() if p != VAL_LABEL)
    tab = tab[tab["period"].isin(periods)]
    models = [m for m in MODELS if m in set(tab["model_id"])]
    v = tab["err_vs_val"]
    lo, hi = min(v.min(), 0) * 1.15, max(v.max(), 0) * 1.15
    fig, axes = plt.subplots(1, len(periods), figsize=(5 * len(periods), 4.2), sharey=True)
    width = 0.8 / len(models)
    for ax, p in zip(np.atleast_1d(axes), periods):
        d = tab[tab["period"] == p]
        for i, m in enumerate(models):
            v = d[d["model_id"] == m].set_index("group")["err_vs_val"].reindex(list(GROUPS))
            x = np.arange(len(GROUPS)) + (i - (len(models) - 1) / 2) * width
            ax.bar(x, v, width * 0.88, color=COLORS[m], label=m, linewidth=0)
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_xticks(range(len(GROUPS)), list(GROUPS.values()), color=INK)
        ax.set_title(f"{p} (test)", color=INK, fontsize=11)
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("Toplam akış hatası, 2021–22 hatasına göre", color=INK2)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(models), frameon=False,
               bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
    fig.suptitle("Gruplara göre tahmin hatası: 0'ın altı = düşük tahmin" + title_note,
                 color=INK, fontsize=12, y=1.13)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_return_by_province(ret: pd.DataFrame, path: Path, models=("M1", "M3"), title_note=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    present = set(ret["model_id"])
    # default M1 vs M3 (no lag vs lag); fall back to whatever exists (e.g. --algo ppml -> M0)
    models = ([m for m in models if m in present]
              or [m for m in MODELS if m in present and m != "naive"][:2])
    ret = ret[ret["period"] != VAL_LABEL]
    years = sorted(ret["period"].unique())
    order = (ret[ret["model_id"] == models[0]].groupby("name")["obs"].sum()
             .sort_values().index.tolist())
    v = ret.loc[ret["model_id"].isin(models), "err_vs_val"]
    lo, hi = min(v.min(), 0) * 1.15, max(v.max(), 0) * 1.15
    fig, axes = plt.subplots(1, len(years), figsize=(5 * len(years), 0.32 * len(order) + 1.6),
                             sharey=True)
    h = 0.8 / len(models)
    for ax, y in zip(np.atleast_1d(axes), years):
        for i, m in enumerate(models):
            v = (ret[(ret["model_id"] == m) & (ret["period"] == y)]
                 .set_index("name")["err_vs_val"].reindex(order))
            pos = np.arange(len(order)) - (i - (len(models) - 1) / 2) * h
            ax.barh(pos, v, h * 0.88, color=COLORS[m], label=m, linewidth=0)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_yticks(range(len(order)), order, color=INK)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_title(f"{y}", color=INK, fontsize=11)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=INK2, length=0)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Bölge dışından gelen göç, 2021–22 hatasına göre", color=INK2)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(models), frameon=False,
               bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
    fig.suptitle("Deprem illerine dönüş: il bazında tahmin hatası" + title_note,
                 color=INK, fontsize=12, y=1.10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main ---
def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: Turkish letters
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default=ROOT / "results" / "predictions.csv", type=Path)
    ap.add_argument("--provinces", default=ROOT / "data" / "provinces.csv", type=Path)
    ap.add_argument("--out-dir", default=ROOT / "results", type=Path)
    ap.add_argument("--fig-dir", default=ROOT / "figures", type=Path)
    ap.add_argument("--algo", default=None, help="xgb (default if present), rf, ...")
    ap.add_argument("--ext", action="store_true", help="17-province zone (quake_ext_flag)")
    ap.add_argument("--fake", action="store_true", help="label figures as synthetic data")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    provinces = pd.read_csv(args.provinces)
    pred = pick_algo(pd.read_csv(args.predictions), args.algo)
    pred = add_groups(add_pred_flow(pred), provinces, "quake_ext_flag" if args.ext else "quake_flag")
    sfx = "_ext" if args.ext else ""
    note = " (17 il)" if args.ext else ""
    if "fake" in str(args.predictions).lower() or args.fake:
        note += "\nSAHTE VERİ: yalnızca kodu denemek için, sonuç değildir"

    tab = errors_by_group(pred)
    ret = return_by_province(pred, provinces)
    top = top_pairs(pred, provinces)
    tab.to_csv(args.out_dir / f"c6_errors_by_group{sfx}.csv", index=False, float_format="%.4f")
    ret.to_csv(args.out_dir / f"c6_return_by_province{sfx}.csv", index=False, float_format="%.4f")
    top.to_csv(args.out_dir / f"c6_top_pairs{sfx}.csv", index=False, float_format="%.0f")
    plot_total_error(tab, args.fig_dir / f"c6_total_error_by_group{sfx}.png", note)
    plot_return_by_province(ret, args.fig_dir / f"c6_return_by_province{sfx}.png", title_note=note)

    con = contrasts(tab)
    con.to_csv(args.out_dir / f"c6_contrasts{sfx}.csv", index=False, float_format="%.4f")

    print("err_vs_val (2021-22 hatasina gore, < 0 = dusuk tahmin):")
    print(tab.pivot_table(index=["model_id", "group"], columns="period", values="err_vs_val",
                          observed=True).round(3).to_string())
    print("\nKarsilastirmalar (diff = first - second):")
    print(con.round(3).to_string(index=False))
    print("->", args.out_dir, args.fig_dir)


if __name__ == "__main__":
    main()
