"""A4: data/distances.csv üretir (sözleşme: src_code, dst_code, dist_km, adjacent; 6480 satır).

Birincil kaynak KGM il-il karayolu mesafe tablosu (Excel, matris). Tablo yalnızca üçgen
olarak dolu olabilir; boş/0 hücreler simetrik karşılığından doldurulur.
Yedek: il merkezi koordinatlarından kuş uçuşu (haversine) mesafe.
adjacent = 1: iki ilin kara sınırı ortak (common._NEIGHBORS). --shapefile verilirse il
sınırlarından hesaplanan komşulukla karşılaştırılır ve farklar yazdırılır.

Kullanım:
  python src/build_distances.py --kgm data/raw/kgm/ilmesafe.xlsx
  python src/build_distances.py --haversine
  python src/build_distances.py --kgm data/raw/kgm/ilmesafe.xlsx --shapefile <il_sinirlari.shp>
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import CODE_TO_NAME, CODES, DATA, adjacency_pairs, centers_df, match_province, read_raw
from clean_edges import parse_matrix


def check_with_shapefile(path, pairs) -> None:
    """Shapefile'daki il poligonlarından komşuluk çıkarıp elle derlenen listeyle karşılaştırır."""
    import geopandas as gpd

    g = gpd.read_file(path)
    name_col = max(g.columns.drop("geometry"),
                   key=lambda c: g[c].map(match_province).notna().sum())
    g["code"] = g[name_col].map(match_province)
    if g["code"].nunique() != 81:
        raise SystemExit(f"Shapefile'da 81 il eşlenemedi ({g['code'].nunique()}), sütun: {name_col}")
    g = g.dissolve("code").to_crs(3857)
    g["geometry"] = g.buffer(50)  # 50 m: sınır çizgilerindeki küçük boşluklar için
    shp = set()
    for a, row in g.iterrows():
        for b in g.index[g.intersects(row.geometry)]:
            if a != b:
                shp.add((int(a), int(b)))
    only_list = sorted((a, b) for a, b in pairs - shp if a < b)
    only_shp = sorted((a, b) for a, b in shp - pairs if a < b)
    fmt = lambda ps: [f"{CODE_TO_NAME[a]}–{CODE_TO_NAME[b]}" for a, b in ps]
    print(f"Shapefile kontrolü: liste {len(pairs)//2}, shapefile {len(shp)//2} komşu çift")
    print(f"  yalnızca listede : {fmt(only_list) or 'yok'}")
    print(f"  yalnızca shapefile'da: {fmt(only_shp) or 'yok'}")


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
    ap.add_argument("--shapefile", help="il sınırları; komşuluk listesini doğrulamak için")
    ap.add_argument("--out", default=str(DATA / "distances.csv"))
    args = ap.parse_args()

    pairs = adjacency_pairs()
    if args.shapefile:
        check_with_shapefile(args.shapefile, pairs)

    out = from_kgm(args.kgm) if args.kgm else haversine()
    out = out[out["src_code"] != out["dst_code"]].copy()
    missing = 81 * 80 - out["dist_km"].notna().sum()
    if missing:
        raise SystemExit(f"{missing} çiftin mesafesi eksik — KGM tablosunu kontrol edin.")
    out["dist_km"] = out["dist_km"].round(1)
    out["adjacent"] = [int((s, d) in pairs) for s, d in zip(out.src_code, out.dst_code)]
    out = out.astype({"src_code": int, "dst_code": int}).sort_values(["src_code", "dst_code"])
    out.to_csv(args.out, index=False, encoding="utf-8")
    kind = "KGM karayolu" if args.kgm else "kuş uçuşu (YEDEK — raporda belirtin)"
    print(f"{args.out} yazıldı: {len(out)} çift, kaynak: {kind}, komşu çift: {out.adjacent.sum() // 2}")
    print(out["dist_km"].describe().round(1).to_string())
    near = out[out.adjacent == 1]["dist_km"]
    print(f"Komşu illerin mesafesi: medyan {near.median():.0f} km, en uzak {near.max():.0f} km")


if __name__ == "__main__":
    main()
