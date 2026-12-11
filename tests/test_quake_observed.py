"""Hand-checkable tests for src/quake_observed.py (observed flows of the zone)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from excess_migration import add_groups  # noqa: E402
from quake_observed import groups_by_year, prior_years, provinces_table  # noqa: E402

PROV = pd.DataFrame({"code": [1, 2, 3], "name": ["A", "B", "C"],
                     "quake_flag": [1, 0, 0], "quake_ext_flag": [1, 1, 0]})


def _edges():
    rows = []
    for y in range(2019, 2026):
        out = 30 if y == 2023 else 10            # zone province 1 sends 3x in 2023
        rows += [(y, 1, 2, out), (y, 1, 3, out), (y, 2, 1, 5), (y, 3, 1, 5), (y, 2, 3, 7), (y, 3, 2, 7)]
    return add_groups(pd.DataFrame(rows, columns=["year", "src_code", "dst_code", "flow"]), PROV)


def test_prior_years_skip_2020_and_shock():
    assert prior_years(range(2018, 2026)) == [2018, 2019, 2021, 2022]


def test_groups_by_year():
    t = groups_by_year(_edges())
    assert t.loc[2022, "cikis"] == 20 and t.loc[2023, "cikis"] == 60
    assert t.loc[2022, "donus"] == 10 and t.loc[2022, "diger"] == 14
    assert t.loc[2023, "zone_net"] == 10 - 60


def test_provinces_table():
    p = provinces_table(_edges(), PROV, "quake_flag").set_index("code")
    assert p.loc[1, "net_prior_avg"] == -10 and p.loc[1, "net_2023"] == -50
    assert p.loc[1, "leave_2023_vs_prior"] == 3.0 and p.loc[1, "return_2025_vs_prior"] == 1.0
