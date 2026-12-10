"""Hand-checkable tests for src/excess_migration.py (C5)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from excess_migration import (add_groups, add_interval, group_calibrate,  # noqa: E402
                              prepare, summary_by_group)

# province 1 is the earthquake zone
PROV = pd.DataFrame({"code": [1, 2, 3], "name": ["A", "B", "C"],
                     "quake_flag": [1, 0, 0], "quake_ext_flag": [1, 1, 0]})


def _pred(rows):
    df = pd.DataFrame(rows, columns=["model_id", "algo", "split", "year",
                                     "src_code", "dst_code", "obs", "pred"])
    df["y_true_log"], df["y_pred_log"] = np.log1p(df.pop("obs")), np.log1p(df.pop("pred"))
    return df


def test_groups():
    d = pd.DataFrame({"src_code": [1, 2, 1, 2], "dst_code": [2, 1, 1, 3]})
    assert add_groups(d, PROV)["group"].tolist() == ["cikis", "donus", "bolge_ici", "diger"]


def test_group_calibration():
    # in 2021-22 the model predicts half of the zone outflow -> factor 2
    p = _pred([("M1", "rf", "val", 2021, 1, 2, 200, 100),
               ("M1", "rf", "shock2023", 2023, 1, 2, 900, 150)])
    df = group_calibrate(prepare(p, PROV, ["M1"]))
    e = df[df["split"] == "shock2023"].iloc[0]
    assert np.isclose(e["cal_factor"], 2.0)
    assert np.isclose(e["exp"], 300.0)          # 150 * 2
    assert np.isclose(e["obs"] - e["exp"], 600.0)


def test_interval_and_excess():
    # val years: observed = expected * exp(+-0.1) on the log1p scale -> narrow band
    rng = np.random.default_rng(0)
    rows = []
    for i in range(400):
        e = float(rng.integers(50, 5000))
        o = np.expm1(np.log1p(e) + rng.choice([-0.1, 0.1]))
        rows.append(("M1", "rf", "val", 2021, 2, 3, o, e))
    rows += [("M1", "rf", "shock2023", 2023, 1, 2, 3000, 1000),   # far above the band
             ("M1", "rf", "shock2023", 2023, 2, 3, 1000, 1000),   # inside
             ("M1", "rf", "shock2023", 2023, 3, 1, 300, 1000)]    # far below
    df = add_interval(prepare(_pred(rows), PROV, ["M1"]))
    e = df[df["split"] == "shock2023"].set_index("group")
    assert e.loc["cikis", "direction"] == 1 and np.isclose(e.loc["cikis", "excess"], 2000, atol=1)
    assert e.loc["diger", "direction"] == 0 and e.loc["diger", "excess_beyond"] == 0
    assert e.loc["donus", "direction"] == -1 and e.loc["donus", "excess"] < 0
    assert e.loc["cikis", "lo"] < 1000 < e.loc["cikis", "hi"]

    s = summary_by_group(df[df["split"] == "shock2023"]).set_index("group")
    assert s.loc["cikis", "n_sig_pos"] == 1 and s.loc["donus", "n_sig_neg"] == 1
    assert np.isclose(s.loc["cikis", "obs_over_exp"], 3.0, atol=0.01)


def test_uses_calibrated_column():
    p = _pred([("M1", "rf", "shock2023", 2023, 1, 2, 300, 100)])
    p["y_pred_flow"] = 250.0
    df = prepare(p, PROV, ["M1"])
    assert np.isclose(df["exp"].iloc[0], 250.0)


if __name__ == "__main__":
    test_groups()
    test_group_calibration()
    test_interval_and_excess()
    test_uses_calibrated_column()
    print("ok")
