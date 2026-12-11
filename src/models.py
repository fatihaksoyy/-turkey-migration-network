"""C3 + C4 - XGBoost / RF / PPML flow prediction and the ablation study.

Time splits (proposal document + plan v3)
  tune  : train 2009-2019, validate on 2021-2022 -> hyperparameters
  refit : train 2009-2019 + 2021-2022 with the chosen hyperparameters
  test  : 2024-2025                              (split = "test")
  2020 and 2023 are shock years and never training targets:
  2020  : predicted by the tuning model (trained <= 2019)   (split = "shock2020")
  2023  : predicted by the refit model, the "no-earthquake"
          expectation for C5                                (split = "shock2023")
  --include-2020 trains on 2020 like a normal year (sensitivity analysis).
  --drop COL ... removes features from every model (sensitivity analysis).
    in_backbone is 1 when the t-1 flow is large relative to the province's
    other flows, so it carries part of the lagged flow into M1/M4. The run
    without it shows how much of the network gain is really past flow:
      python src/models.py --models M1 M4 --drop in_backbone \
                           --out-dir results/no_backbone --fig-dir figures/no_backbone
    Write it to its own folder; predictions.csv keeps the model ids M1/M4.

Models (features.FEATURE_SETS)
  naive : y_hat = log1p(w_{t-1})
  M0    : gravity only            (ppml = Poisson GLM, plus xgb / rf)
  M1    : gravity + network       (no lagged flow)
  M2    : gravity + lagged flow
  M3    : gravity + network + lagged flow
  M4    : gravity + network, target = change; y_hat = lag1_log + change_hat

Outputs
  <out-dir>/predictions.csv  model_id, algo, split, year, src_code, dst_code,
                             y_true_log, y_pred_log, y_pred_flow   (-> Nazlı, C5/C6)
                             y_pred_flow = bias-corrected count (smearing), use it
                             for anything on the raw scale (totals, excess migration)
  <out-dir>/ablation.csv     RMSE, MAE, R² (log1p); CPC, top-5% MAE, total_ratio
                             (raw, on y_pred_flow); Spearman
  <out-dir>/smearing.csv     smearing factor per model (validation years)
  <out-dir>/best_params.json
  <fig-dir>/shap_<model>_xgb.png, <out-dir>/shap_importance.csv

Usage:
  python src/models.py --table features/fake/ml_table.csv --out-dir results/fake \
                       --fig-dir figures/fake --fast
  python src/models.py            # real table features/ml_table.csv
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import FEATURE_SETS, KEY, TARGET  # noqa: E402


def drop_features(drop):
    """Remove columns from every feature set (in place; --drop)."""
    known = {c for cols in FEATURE_SETS.values() for c in cols}
    unknown = set(drop) - known
    if unknown:
        raise SystemExit(f"--drop: unknown features {sorted(unknown)}")
    for m, cols in FEATURE_SETS.items():
        FEATURE_SETS[m] = [c for c in cols if c not in drop]

VAL_YEARS = [2021, 2022]
TEST_YEARS = [2024, 2025]
# Never used as training targets (proposal: "2020 and 2023 treated as shock
# years"). As t-1 inputs they stay: 2021 and 2024 rows carry prev_shock = 1.
SHOCK_YEARS = [2020, 2023]
SEED = 42


# ---------------------------------------------------------------- metrics ---
def cpc(t, p):
    """Common part of commuters on raw counts: 2*sum(min(T, T_hat)) / (sum T + sum T_hat)."""
    return 2 * np.minimum(t, p).sum() / (t.sum() + p.sum())


# Models fitted on log1p(w) predict roughly E[log(1+w)]; exp() of that is
# below E[1+w] (Jensen), so raw totals come out too low. PPML fits the count
# itself and the naive baseline is a count, so they need no correction.
NO_SMEARING = {"ppml", "naive"}


def smearing_factors(pred: pd.DataFrame) -> pd.DataFrame:
    """Retransformation factor per model, from the validation years (out of
    sample; tree models overfit their training years):
        S = sum(1 + w) / sum(exp(y_pred_log))
    so that predicted and observed totals match in 2021-22. A ratio-of-totals
    calibration inspired by Duan's (1983) smearing estimate, not the same
    method: Duan averages exp(training residual), which assumes equal
    log-variance for small and large flows and on the fake data left RF
    totals ~12% low. Note: 2021-22 also choose the hyperparameters, so
    validation scores are slightly optimistic. Raw prediction:
        w_hat = S * exp(y_pred_log) - 1"""
    va = pred[pred["split"] == "val"]
    num = np.expm1(va["y_true_log"]).add(1).groupby([va["model_id"], va["algo"]]).sum()
    den = np.exp(va["y_pred_log"]).groupby([va["model_id"], va["algo"]]).sum()
    s = (num / den).rename("smearing").reset_index()
    s.loc[s["algo"].isin(NO_SMEARING), "smearing"] = 1.0
    return s


def add_flow(pred: pd.DataFrame, smear: pd.DataFrame) -> pd.DataFrame:
    out = pred.merge(smear, on=["model_id", "algo"], how="left")
    out["y_pred_flow"] = np.clip(out["smearing"] * np.exp(out["y_pred_log"]) - 1, 0, None)
    return out.drop(columns="smearing")


def evaluate(df: pd.DataFrame) -> dict:
    yt, yp = df["y_true_log"].to_numpy(), df["y_pred_log"].to_numpy()
    rho = [spearmanr(g["y_true_log"], g["y_pred_log"])[0] for _, g in df.groupby("year")]
    raw_t = np.expm1(yt)
    raw_p = (df["y_pred_flow"].to_numpy() if "y_pred_flow" in df
             else np.clip(np.expm1(yp), 0, None))
    top = raw_t >= np.quantile(raw_t, 0.95)
    return {
        "rmse_log": float(np.sqrt(np.mean((yt - yp) ** 2))),
        "mae_log": float(np.mean(np.abs(yt - yp))),
        "r2_log": float(r2_score(yt, yp)),
        "cpc": float(cpc(raw_t, raw_p)),
        "spearman": float(np.mean(rho)),
        "mae_top5_raw": float(np.mean(np.abs(raw_t[top] - raw_p[top]))),
        "total_ratio": float(raw_p.sum() / raw_t.sum()),
        "n": len(df),
    }


# ----------------------------------------------------------------- models ---
def usable(cols, train):
    """Drop columns that are all NaN or constant in the training years."""
    return [c for c in cols if train[c].notna().any() and train[c].nunique(dropna=True) > 1]


def fit_xgb(X, y, params, Xv=None, yv=None):
    from xgboost import XGBRegressor
    m = XGBRegressor(objective="reg:squarederror", tree_method="hist", random_state=SEED,
                     n_jobs=-1, subsample=0.8, colsample_bytree=0.8, **params)
    if Xv is not None:
        m.set_params(early_stopping_rounds=50)
        m.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
    else:
        m.fit(X, y, verbose=False)
    return m


def fit_rf(X, y, params):
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)
    return m.fit(X, y)


def fit_ppml(X, flow):
    import statsmodels.api as sm
    return sm.GLM(flow, sm.add_constant(X, has_constant="add"),
                  family=sm.families.Poisson()).fit(maxiter=200)


def grids(fast):
    if fast:
        return ({"max_depth": [6], "learning_rate": [0.1], "n_estimators": [400]},
                {"n_estimators": [100], "min_samples_leaf": [5], "max_features": [0.5],
                 "max_samples": [0.3]})
    return ({"max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1], "n_estimators": [2000]},
            {"n_estimators": [300], "min_samples_leaf": [2, 10], "max_features": [0.33, 0.6],
             "max_samples": [0.5]})


def expand(grid):
    keys = list(grid)
    return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]


class Prepared:
    """Feature matrix with train-year medians for RF (XGB keeps NaN)."""

    def __init__(self, train, cols):
        self.cols = cols
        self.med = train[cols].median()

    def X(self, df, fill):
        x = df[self.cols]
        return x.fillna(self.med) if fill else x


def to_log(model_id, df, pred):
    """Model output -> predicted log1p(w_t)."""
    return df["lag1_log"].to_numpy() + pred if TARGET[model_id] == "y_change" else pred


def _predict(model_id, algo, m, prep, cols, df, fill):
    if algo == "ppml":
        import statsmodels.api as sm
        return np.log1p(m.predict(sm.add_constant(df[cols].fillna(prep.med),
                                                  has_constant="add")))
    return to_log(model_id, df, m.predict(prep.X(df, fill)))


def split_frames(table, shocks):
    """Rows predicted by the tuning model (val + 2020) and by the refit model."""
    va = table[table["year"].isin(VAL_YEARS)]
    early = table[table["year"].isin([y for y in shocks if y < VAL_YEARS[0]])]
    late = table[table["year"].isin(TEST_YEARS + [y for y in shocks if y > VAL_YEARS[-1]])]
    return va, early, late


def run_model(model_id, algo, table, tr, refit, shocks, xgb_grid, rf_grid):
    """Tune on (tr, val), refit on `refit`.

    The tuning model (trained up to 2019) also predicts 2020, so the pandemic
    year gets a "no-shock" expectation that never saw 2020 or later years.
    The refit model (trained up to 2022) predicts 2023-2025.
    """
    va, early, late = split_frames(table, shocks)
    cols = usable(FEATURE_SETS[model_id], refit)
    target = TARGET[model_id]
    fill = algo != "xgb"

    def yv(df):
        return df[target].to_numpy()

    if algo == "ppml":
        cols_tr = usable(cols, tr)  # prev_shock is constant in the tuning years
        prep_t = Prepared(tr, cols_tr)
        best_m, best, cols_t = fit_ppml(tr[cols_tr].fillna(prep_t.med), tr["flow"]), {}, cols_tr
    else:
        prep_t, cols_t = Prepared(tr, cols), cols
        best, best_m, best_score = None, None, np.inf
        for p in expand(xgb_grid if algo == "xgb" else rf_grid):
            if algo == "xgb":
                m = fit_xgb(prep_t.X(tr, fill), yv(tr), p, prep_t.X(va, fill), yv(va))
                p = {**p, "n_estimators": int(m.best_iteration) + 1}
            else:
                m = fit_rf(prep_t.X(tr, fill), yv(tr), p)
            pred = to_log(model_id, va, m.predict(prep_t.X(va, fill)))
            score = np.sqrt(np.mean((va["y_log"].to_numpy() - pred) ** 2))
            if score < best_score:
                best, best_m, best_score = p, m, score
    rows = [frame(model_id, algo, va, _predict(model_id, algo, best_m, prep_t, cols_t, va, fill),
                  "val")]
    if len(early):
        rows.append(frame(model_id, algo, early,
                          _predict(model_id, algo, best_m, prep_t, cols_t, early, fill)))

    # refit on the training + validation years with the chosen parameters
    prep = Prepared(refit, cols)
    if algo == "ppml":
        m = fit_ppml(refit[cols].fillna(prep.med), refit["flow"])
    elif algo == "xgb":
        m = fit_xgb(prep.X(refit, fill), yv(refit), best)
    else:
        m = fit_rf(prep.X(refit, fill), yv(refit), best)
    rows.append(frame(model_id, algo, late, _predict(model_id, algo, m, prep, cols, late, fill)))
    return pd.concat(rows), best, (m, prep, cols, late)


def frame(model_id, algo, df, pred, split=None):
    """split: given, or 'test' for test years and 'shock<year>' for shock years."""
    out = df[KEY].copy()
    out.insert(0, "model_id", model_id)
    out.insert(1, "algo", algo)
    out.insert(2, "split", split if split else np.where(
        df["year"].isin(TEST_YEARS), "test", "shock" + df["year"].astype(str)))
    out["y_true_log"] = df["y_log"].to_numpy()
    out["y_pred_log"] = np.asarray(pred)
    return out


def naive(table, shocks):
    va, early, late = split_frames(table, shocks)
    return pd.concat([frame("naive", "naive", va, va["lag1_log"], "val")]
                     + [frame("naive", "naive", d, d["lag1_log"]) for d in (early, late) if len(d)])


# ------------------------------------------------------------------- SHAP ---
def shap_plot(model_id, fitted, fig_dir, n=3000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    m, prep, cols, out_df = fitted
    X = prep.X(out_df[out_df["year"].isin(TEST_YEARS)], fill=False)
    X = X.sample(min(n, len(X)), random_state=SEED)
    sv = shap.TreeExplainer(m).shap_values(X)
    imp = pd.Series(np.abs(sv).mean(0), index=cols).sort_values(ascending=False)

    plt.figure()
    shap.summary_plot(sv, X, max_display=15, show=False)
    plt.title(f"SHAP – {model_id} XGBoost (test 2024–25)")
    plt.tight_layout()
    path = fig_dir / f"shap_{model_id}_xgb.png"
    plt.savefig(path, dpi=150)
    plt.close("all")
    return imp.rename(model_id)


# ------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=ROOT / "features" / "ml_table.csv", type=Path)
    ap.add_argument("--out-dir", default=ROOT / "results", type=Path)
    ap.add_argument("--fig-dir", default=ROOT / "figures", type=Path)
    ap.add_argument("--models", nargs="+", default=["M0", "M1", "M2", "M3", "M4"])
    ap.add_argument("--algos", nargs="+", default=["xgb", "rf", "ppml"])
    ap.add_argument("--fast", action="store_true", help="one setting per algo (quick check)")
    ap.add_argument("--no-shap", action="store_true")
    ap.add_argument("--include-2020", action="store_true",
                    help="sensitivity analysis: train on 2020 like a normal year")
    ap.add_argument("--drop", nargs="+", default=[], metavar="COL",
                    help="sensitivity analysis: remove these features, e.g. in_backbone")
    args = ap.parse_args()
    if args.drop:
        drop_features(args.drop)
        print(f"dropped features: {args.drop}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(args.table)
    shocks = [y for y in SHOCK_YEARS if not (args.include_2020 and y == 2020)]
    normal = ~table["year"].isin(shocks)
    tr = table[normal & (table["year"] < VAL_YEARS[0])]
    refit = table[normal & (table["year"] <= VAL_YEARS[-1])]
    print(f"train {sorted(int(y) for y in tr.year.unique())} ({len(tr)}), val {VAL_YEARS}, "
          f"test {TEST_YEARS}, shock years (not trained on) {shocks}")
    xgb_grid, rf_grid = grids(args.fast)

    preds, params, fitted = [naive(table, shocks)], {}, {}
    for model_id in args.models:
        for algo in args.algos:
            if algo == "ppml" and model_id != "M0":
                continue  # PPML is the gravity baseline only (Ramazan's C2)
            t0 = time.time()
            p, best, fit = run_model(model_id, algo, table, tr, refit, shocks, xgb_grid, rf_grid)
            preds.append(p)
            params[f"{model_id}_{algo}"] = best
            fitted[(model_id, algo)] = fit
            print(f"  {model_id:2} {algo:4} {time.time() - t0:5.1f}s  {best}", flush=True)

    pred = pd.concat(preds, ignore_index=True)
    smear = smearing_factors(pred)
    pred = add_flow(pred, smear)
    pred.to_csv(args.out_dir / "predictions.csv", index=False, float_format="%.6g")
    smear.to_csv(args.out_dir / "smearing.csv", index=False, float_format="%.4f")

    rows = [{"model_id": m, "algo": a, "split": s, **evaluate(g)}
            for (m, a, s), g in pred.groupby(["model_id", "algo", "split"], sort=False)]
    abl = pd.DataFrame(rows)
    abl.to_csv(args.out_dir / "ablation.csv", index=False, float_format="%.4f")
    (args.out_dir / "best_params.json").write_text(
        json.dumps({**params, "_dropped_features": args.drop}, indent=2))

    show = abl[abl["split"].isin(["val", "test"])].pivot_table(
        index=["model_id", "algo"], columns="split", values=["rmse_log", "r2_log", "cpc", "total_ratio"])
    print(show.round(3).to_string())

    if not args.no_shap:
        imps = [shap_plot(m, fitted[(m, "xgb")], args.fig_dir)
                for m in ("M1", "M3") if (m, "xgb") in fitted]
        if imps:
            pd.concat(imps, axis=1).to_csv(args.out_dir / "shap_importance.csv",
                                           float_format="%.4f")
    print("->", args.out_dir)


if __name__ == "__main__":
    main()
