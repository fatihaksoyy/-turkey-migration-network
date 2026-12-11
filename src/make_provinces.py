"""data/provinces.csv üretir (sözleşme: code, name, nuts1, nuts2, quake_flag, quake_ext_flag).

Kullanım:  python src/make_provinces.py
"""
from common import DATA, provinces_df


def main() -> None:
    df = provinces_df()
    assert len(df) == 81 and df["code"].is_unique
    assert df["quake_flag"].sum() == 11 and df["quake_ext_flag"].sum() == 17
    out = DATA / "provinces.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"{out} yazıldı: {len(df)} il, {df.nuts2.nunique()} NUTS-2, {df.nuts1.nunique()} NUTS-1")


if __name__ == "__main__":
    main()
