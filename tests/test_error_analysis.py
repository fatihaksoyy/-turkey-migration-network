"""Hand-checkable tests for src/error_analysis.py (C6)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from error_analysis import (add_groups, add_pred_flow, contrasts, errors_by_group,  # noqa: E402
                            return_by_province)

PROV = pd.DataFrame({"code": [1, 2, 3], "name": ["A", "B", "C"],
                     "quake_flag": [1, 0, 0], "quake_ext_flag": [1, 1, 0]})


def _pred(rows):
    df = pd.DataFrame(rows, columns=["model_id", "algo", "split", "year",
                                     "src_code", "dst_code", "obs", "pred"])
    df["y_true_log"], df["y_pred_log"] = np.log1p(df.pop("obs")), np.log1p(df.pop("pred"))
    return add_pred_flow(df)


def test_groups():
    p = _pred([("M1", "rf", "test", 2024, s, d, 10, 10)
               for s in (1, 2, 3) for d in (1, 2, 3) if s != d])
    g = add_groups(p, PROV).set_index(["src_code", "dst_code"])["group"]
    assert g[(1, 2)] == "cikis" and g[(1, 3)] == "cikis"
    assert g[(2, 1)] == "donus" and g[(3, 1)] == "donus"
    assert g[(2, 3)] == "diger" and g[(3, 2)] == "diger"
    g17 = add_groups(p, PROV, "quake_ext_flag").set_index(["src_code", "dst_code"])["group"]
    assert g17[(1, 2)] == "diger"  # both in the 17-province zone


def test_return_under_prediction():
    # return flows 100 + 300 observed, model says 50 + 150 -> total -50 %
    p = add_groups(_pred([
        ("M1", "rf", "test", 2024, 2, 1, 100, 50),
        ("M1", "rf", "test", 2024, 3, 1, 300, 150),
        ("M1", "rf", "test", 2024, 1, 2, 200, 200),
        ("M1", "rf", "val", 2021, 2, 1, 100, 100),
    ]), PROV)
    tab = errors_by_group(p).set_index(["period", "group"])
    assert np.isclose(tab.loc[("2024", "donus"), "total_err"], -0.5)
    assert tab.loc[("2024", "donus"), "under_share"] == 1.0
    assert tab.loc[("2024", "donus"), "bias_log"] < 0
    assert np.isclose(tab.loc[("2024", "cikis"), "total_err"], 0.0)
    assert np.isclose(tab.loc[("2021-22", "donus"), "total_err"], 0.0)

    ret = return_by_province(p, PROV).set_index("period")
    assert (ret["name"] == "A").all()
    assert np.isclose(ret.loc["2024", "obs"], 400) and np.isclose(ret.loc["2024", "pred"], 200)
    assert np.isclose(ret.loc["2024", "err_vs_val"], -0.5)  # val error was 0


def test_contrasts():
    # cikis pairs (1 -> 2): lagged models +40 % in 2024, no-lag 0 %; all 0 in 2025
    rows = []
    for m, err24 in [("M1", 0.0), ("M4", 0.0), ("M2", 0.4), ("M3", 0.4)]:
        rows += [(m, "rf", "val", 2021, 1, 2, 100, 100),
                 (m, "rf", "test", 2024, 1, 2, 100, 100 * (1 + err24)),
                 (m, "rf", "test", 2025, 1, 2, 100, 100)]
    con = contrasts(errors_by_group(add_groups(_pred(rows), PROV)))
    con = con[con["group"] == "cikis"].set_index(["contrast", "model_id"])["diff"]
    assert np.isclose(con[("lag-nolag 2024", "M2M3-M1M4")], 0.4)
    assert np.isclose(con[("lag-nolag 2025", "M2M3-M1M4")], 0.0)
    assert np.isclose(con[("2024-2025", "M2")], 0.4)
    assert np.isclose(con[("2024-2025", "M1")], 0.0)


def test_pred_flow_column():
    # calibrated y_pred_flow (x2) changes raw totals but not err_vs_val
    rows = [("M1", "rf", "val", 2021, 2, 1, 100, 50), ("M1", "rf", "test", 2024, 2, 1, 100, 25)]
    p = _pred(rows)
    p2 = p.drop(columns="pred_flow").assign(y_pred_flow=lambda d: 2 * np.expm1(d["y_pred_log"]))
    a = errors_by_group(add_groups(p, PROV)).set_index("period")
    b = errors_by_group(add_groups(add_pred_flow(p2), PROV)).set_index("period")
    assert np.isclose(a.loc["2024", "total_err"], -0.75) and np.isclose(b.loc["2024", "total_err"], -0.5)
    assert np.isclose(a.loc["2024", "err_vs_val"], b.loc["2024", "err_vs_val"])  # -0.5 both


if __name__ == "__main__":
    test_pred_flow_column()
    test_groups()
    test_return_under_prediction()
    test_contrasts()
    print("ok")
