"""A4: data/distances.csv üretir (sözleşme: src_code, dst_code, dist_km; 6480 satır).

Birincil kaynak KGM il-il karayolu mesafe tablosu (Excel, matris). Tablo yalnızca üçgen
olarak dolu olabilir; boş/0 hücreler simetrik karşılığından doldurulur.
Yedek: il merkezi koordinatlarından kuş uçuşu (haversine) mesafe.

Kullanım:
  python src/build_distances.py --kgm data/raw/kgm/il_mesafe.xlsx
  python src/build_distances.py --haversine
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import CODES, DATA, centers_df, read_raw
from clean_edges import parse_matrix


def from_kgm(path) -> pd.DataFrame:
    raw = read_raw(path)
    df, unmatched, _ = parse_matrix(raw, rows_role="src")
    if unmatched:
        print(f"  uyarı, tanınmayan etiketler: {sorted(unmatched)[:10]}")
    m = df.pivot_table(index="src_code", columns="dst_code", values="flow", aggfunc="first")
    m = m.reindex(index=CODES, columns=CODES).replace(0, np.nan)
    m = m.combine_first(m.T)  # üçgen tabloyu simetrik tamamla
    out = m.stack().rename("dist_km").reset_index()
    out.columns = ["src_code", "dst_code", "dist_km"]
    return out


def haversine() -> pd.DataFrame:
    c = centers_df().set_index("code").loc[CODES]
    lat, lon = np.radians(c["lat"].to_numpy()), np.radians(c["lon"].to_numpy())
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    d = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    out = pd.DataFrame(d, index=CODES, columns=CODES).stack().reset_index()
    out.columns = ["src_code", "dst_code", "dist_km"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--kgm", help="KGM il-il mesafe Excel dosyası")
    g.add_argument("--haversine", action="store_true", help="yedek: kuş uçuşu mesafe")
    ap.add_argument("--out", default=str(DATA / "distances.csv"))
    args = ap.parse_args()

    out = from_kgm(args.kgm) if args.kgm else haversine()
    out = out[out["src_code"] != out["dst_code"]]
    missing = 81 * 80 - out["dist_km"].notna().sum()
    if missing:
        raise SystemExit(f"{missing} çiftin mesafesi eksik — KGM tablosunu kontrol edin.")
    out["dist_km"] = out["dist_km"].round(1)
    out.to_csv(args.out, index=False, encoding="utf-8")
    kind = "KGM karayolu" if args.kgm else "kuş uçuşu (YEDEK — raporda belirtin)"
    print(f"{args.out} yazıldı: {len(out)} çift, kaynak: {kind}")
    print(out["dist_km"].describe().round(1).to_string())


if __name__ == "__main__":
    main()
