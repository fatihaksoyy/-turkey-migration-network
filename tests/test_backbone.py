"""Hand-checkable tests for the disparity filter.

Run: python tests/test_backbone.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from backbone import disparity_filter  # noqa: E402


def test_out_side():
    # Node 1 sends 60, 10, 10, 10, 10 (s_out = 100, k_out = 5).
    # 60: p = 0.6 -> alpha = 0.4^4 = 0.0256 (< 0.05, kept)
    # 10: p = 0.1 -> alpha = 0.9^4 = 0.6561
    e = pd.DataFrame({"year": 2020, "src_code": 1,
                      "dst_code": [2, 3, 4, 5, 6], "flow": [60, 10, 10, 10, 10]})
    bb = disparity_filter(e).set_index("dst_code")
    assert abs(bb.loc[2, "alpha_out"] - 0.4 ** 4) < 1e-12
    assert abs(bb.loc[3, "alpha_out"] - 0.9 ** 4) < 1e-12
    # every target has a single incoming edge -> in side keeps it (OR rule)
    assert (bb["alpha_in"] == 0).all()
    assert bb["in_backbone"].sum() == 5


def test_or_rule():
    # Edge 1->2 is weak for sender 1 but is the main source for receiver 2.
    rows = [(1, 2, 10)] + [(1, j, 90) for j in (3, 4, 5)] \
         + [(k, 2, 1) for k in (6, 7, 8, 9)]
    e = pd.DataFrame(rows, columns=["src_code", "dst_code", "flow"]).assign(year=2020)
    bb = disparity_filter(e).set_index(["src_code", "dst_code"])
    edge = bb.loc[(1, 2)]
    # out: p = 10/280, k = 4 -> alpha ~ 0.896 (not significant)
    assert edge["alpha_out"] > 0.05
    # in: p = 10/14, k = 5 -> alpha = (4/14)^4 ~ 0.0067 (significant)
    assert abs(edge["alpha_in"] - (4 / 14) ** 4) < 1e-12
    assert edge["in_backbone"] == 1


def test_zero_flow_dropped():
    e = pd.DataFrame({"year": 2020, "src_code": 1, "dst_code": [2, 3], "flow": [5, 0]})
    assert len(disparity_filter(e)) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
