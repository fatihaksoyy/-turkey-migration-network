"""Leakage and shape tests for the C1 feature table and the C4 metrics.

Run: python -m pytest tests/test_features.py   (or python tests/test_features.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import FEATURE_SETS, build_table, check_no_leakage  # noqa: E402
from models import cpc, evaluate, frame, split_frames  # noqa: E402


def tiny():
    """3 provinces, 4 years. flow(s, d, y) = 100*s + 10*d + (y - 2000)."""
    years, codes = [2018, 2019, 2020, 2021], [1, 2, 3]
    edges = pd.DataFrame([(y, s, d, 100 * s + 10 * d + (y - 2000))
                          for y in years for s in codes for d in codes if s != d],
                         columns=["year", "src_code", "dst_code", "flow"])
    nodes = pd.DataFrame([(y, c, 1000 * c + y, 10 * c, 0, 5.0 + c)
                          for y in years for c in codes],
                         columns=["year", "code", "population", "gdp_pc",
                                  "gdp_imputed", "unemployment"])
    dist = pd.DataFrame([(s, d, 50 * (s + d)) for s in codes for d in codes if s != d],
                        columns=["src_code", "dst_code", "dist_km"])
    nm = pd.DataFrame([(y, c, 1, 1, 0, y / 1e4, 0, 0, 1, 1, 0.5, c, np.nan)
                       for y in years for c in codes],
                      columns=["year", "code", "in_str", "out_str", "net_mig", "pagerank",
                               "betweenness", "closeness", "in_deg_bb", "out_deg_bb",
                               "clustering_bb", "comm_leiden", "comm_louvain_sym"])
    return edges, nodes, dist, nm


def test_lags_come_from_previous_years():
    edges, nodes, dist, nm = tiny()
    t = build_table(edges, nodes, dist, node_metrics=nm).set_index(["year", "src_code", "dst_code"])
    r = t.loc[(2020, 1, 2)]
    assert r["flow"] == 100 + 20 + 20
    assert np.isclose(r["lag1_log"], np.log1p(100 + 20 + 19))
    assert np.isclose(r["lag2_log"], np.log1p(100 + 20 + 18))
    assert np.isclose(r["lag1_rev_log"], np.log1p(200 + 10 + 19))        # 2 -> 1 in 2019
    assert np.isclose(r["y_change"], np.log1p(140) - np.log1p(139))
    assert np.isclose(r["log_pop_src"], np.log(1000 + 2019))             # population of t-1
    assert np.isclose(r["src_pagerank"], 2019 / 1e4)                    # metrics of t-1
    assert r["prev_shock"] == 0 and t.loc[(2021, 1, 2), "prev_shock"] == 1
    assert t.loc[(2019, 1, 2), "lag2_log"] != t.loc[(2019, 1, 2), "lag2_log"]  # NaN
    check_no_leakage(edges, t.reset_index())


def test_first_year_dropped_and_feature_sets_exist():
    edges, nodes, dist, nm = tiny()
    t = build_table(edges, nodes, dist, node_metrics=nm)
    assert t["year"].min() == 2019 and len(t) == 3 * 6
    for cols in FEATURE_SETS.values():
        assert set(cols) <= set(t.columns)
    assert not set(FEATURE_SETS["M1"]) & {"lag1_log", "lag2_log", "lag1_rev_log"}


def test_cpc():
    y = np.log1p(np.array([10.0, 20.0, 30.0]))
    assert np.isclose(cpc(y, y), 1.0)
    # T = (10, 20), T_hat = (20, 10): 2*(10+10) / (30+30) = 2/3
    assert np.isclose(cpc(np.log1p([10.0, 20.0]), np.log1p([20.0, 10.0])), 2 / 3)


def test_r2_and_shock_splits():
    df = pd.DataFrame({"year": [2024] * 4, "y_true_log": [1.0, 2.0, 3.0, 4.0],
                       "y_pred_log": [1.0, 2.0, 3.0, 4.0]})
    assert np.isclose(evaluate(df)["r2_log"], 1.0)
    df["y_pred_log"] = 2.5                      # predicting the mean -> R² = 0
    assert np.isclose(evaluate(df)["r2_log"], 0.0)

    t = pd.DataFrame({"year": range(2019, 2026), "src_code": 1, "dst_code": 2,
                      "y_log": 1.0, "lag1_log": 1.0})
    va, early, late = split_frames(t, [2020, 2023])
    assert list(va.year) == [2021, 2022] and list(early.year) == [2020]
    assert list(late.year) == [2023, 2024, 2025]
    f = frame("naive", "naive", late, late["lag1_log"])
    assert list(f.split) == ["shock2023", "test", "test"]
    assert list(frame("naive", "naive", early, early["lag1_log"]).split) == ["shock2020"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
