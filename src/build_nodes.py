"""A3: data/nodes.csv üretir.

Sözleşme: year, code, population, gdp_pc, gdp_imputed, unemployment  (81 il x yıl)

Girdi: TÜİK MEDAS dışa aktarımları (XLS/XLSX/CSV), her gösterge için bir ya da birkaç dosya.
  --population    il düzeyi ADNKS nüfusu
  --gdp           il düzeyi kişi başına GSYH (TL)
  --unemployment  işsizlik oranı (%); il ya da İBBS-2 (NUTS-2) düzeyi olabilir, kendisi anlar.
                  İBBS-2 düzeyindeyse her il kendi bölgesinin değerini alır.
Tablo düzeni otomatik tanınır: yıl sütunu + bölge satırları (uzun) ya da yıllar sütunlarda (geniş).

Eksik yıllar:
  - GSYH yayımlanmamış yıllar (ör. 2025) son yayımlanan yılın değeriyle doldurulur, gdp_imputed = 1.
  - İşsizlik eksik yıllar en yakın önceki yılla doldurulur ve uyarı yazdırılır.

Kullanım:
  python src/build_nodes.py --population data/raw/nodes/nufus*.xls --gdp data/raw/nodes/gsyh.xls \
      --unemployment data/raw/nodes/issizlik.xls --years 2008-2025
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import pandas as pd

from common import CODES, DATA, match_province, provinces_df, read_raw, year_from_text

NUTS2_RE = re.compile(r"\bTR[1-9A-C][0-9]\b")


def _num(x):
    """Sayı ya da None. Nüfus/GSYH'de '-' eksik demektir (sıfır değil)."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace(" ", "").replace(" ", "")
    if s in {"", "-", "–", "..", "."}:
        return None
    if re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", s):  # 1.234.567,8
        s = s.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", s):  # 1,234,567.8
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _key(label, level: str):
    if label is None or (isinstance(label, float) and pd.isna(label)):
        return None
    if level == "nuts2":
        m = NUTS2_RE.search(str(label))
        return m.group(0) if m else None
    return match_province(label)


def _pure_year(v):
    s = str(v).strip()
    if isinstance(v, float) and v.is_integer():
        s = str(int(v))
    return int(s) if re.fullmatch(r"(19|20)\d\d", s) else None


def parse_panel(raw: pd.DataFrame, level: str) -> pd.DataFrame:
    """MEDAS tablosundan (year, key, value) çıkarır. key: plaka kodu ya da NUTS-2 kodu."""
    # Geniş düzen: bir satırda en az 3 hücre yalnızca yıl
    for r in range(min(40, len(raw))):
        ycols = {c: _pure_year(v) for c, v in enumerate(raw.iloc[r]) if _pure_year(v)}
        if len(ycols) >= 3:
            recs = []
            for rr in range(r + 1, len(raw)):
                row = raw.iloc[rr]
                k = next((_key(v, level) for v in row if _key(v, level) is not None), None)
                if k is None:
                    continue
                for c, y in ycols.items():
                    recs.append((y, k, _num(row.iat[c])))
            return pd.DataFrame(recs, columns=["year", "key", "value"])

    # Devrik geniş düzen (MEDAS'ta Düzey sütunda): bir satırda en az 3 bölge etiketi,
    # altındaki satırlarda etiketlerin solunda bir yıl hücresi
    for r in range(min(40, len(raw))):
        kcols = {c: _key(v, level) for c, v in enumerate(raw.iloc[r]) if _key(v, level) is not None}
        if len(kcols) >= 3:
            first = min(kcols)
            recs = []
            for rr in range(r + 1, len(raw)):
                row = raw.iloc[rr]
                y = next((_pure_year(v) for v in list(row)[:first] if _pure_year(v)), None)
                if y is None:
                    continue
                for c, k in kcols.items():
                    recs.append((y, k, _num(row.iat[c])))
            return pd.DataFrame(recs, columns=["year", "key", "value"])

    # Uzun düzen: yıl sütunu (ileri doldurulur) + bölge etiketi + değer (etiketin sağındaki son sayı)
    recs, year = [], None
    for r in range(len(raw)):
        row = list(raw.iloc[r])
        lab_i = next((i for i, v in enumerate(row) if _key(v, level) is not None), None)
        for v in row[: lab_i if lab_i is not None else len(row)]:
            if _pure_year(v):
                year = _pure_year(v)
        if lab_i is None or year is None:
            continue
        vals = [_num(v) for v in row[lab_i + 1:]]
        vals = [v for v in vals if v is not None]
        if len(vals) > 1:
            raise ValueError(f"Satırda birden fazla sayı var, hangi sütun? satır {r}: {row}")
        recs.append((year, _key(row[lab_i], level), vals[0] if vals else None))
    return pd.DataFrame(recs, columns=["year", "key", "value"])


def load(patterns, level="auto", what="") -> tuple[pd.DataFrame, str]:
    paths = sorted({Path(p) for pat in patterns for p in (glob.glob(pat) or [pat])})
    frames = []
    for p in paths:
        raw = read_raw(p)
        lv = level
        if lv == "auto":
            prov = raw.map(lambda v: match_province(v) is not None).to_numpy().sum()
            nuts = raw.map(lambda v: bool(NUTS2_RE.search(str(v)))).to_numpy().sum()
            lv = "nuts2" if nuts > prov else "province"
        df = parse_panel(raw, lv).assign(level=lv)
        print(f"  {what}: {p.name} -> {lv}, {df.key.nunique()} bölge, yıllar "
              f"{df.year.min()}–{df.year.max()}")
        frames.append(df)
    if not frames:
        raise SystemExit(f"{what} dosyası bulunamadı: {patterns}")
    df = pd.concat(frames).dropna(subset=["value"])
    levels = df.level.unique()
    if len(levels) > 1:
        raise SystemExit(f"{what}: dosyalar farklı düzeyde ({levels}); ayrı ayrı verin.")
    conflict = df.groupby(["year", "key"]).value.nunique()
    if (conflict > 1).any():
        raise SystemExit(f"{what}: aynı yıl/bölge için farklı değerler:\n{conflict[conflict > 1].head()}")
    return df.drop_duplicates(["year", "key"]), levels[0]


def to_province(df: pd.DataFrame, level: str) -> pd.DataFrame:
    if level == "province":
        return df.rename(columns={"key": "code"})[["year", "code", "value"]]
    prov = provinces_df()[["code", "nuts2"]]
    out = prov.merge(df, left_on="nuts2", right_on="key", how="left")
    miss = sorted(set(prov.nuts2) - set(df.key))
    if miss:
        raise SystemExit(f"İşsizlikte eksik NUTS-2 bölgeleri: {miss}")
    return out[["year", "code", "value"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--population", nargs="+", required=True)
    ap.add_argument("--gdp", nargs="+", required=True)
    ap.add_argument("--unemployment", nargs="+", required=True)
    ap.add_argument("--unemployment-level", choices=["auto", "province", "nuts2"], default="auto")
    ap.add_argument("--years", default="2008-2025")
    ap.add_argument("--out", default=str(DATA / "nodes.csv"))
    args = ap.parse_args()
    y0, y1 = (int(x) for x in args.years.split("-"))
    years = list(range(y0, y1 + 1))
    grid = pd.MultiIndex.from_product([years, CODES], names=["year", "code"])

    pop, lv = load(args.population, "province", "nüfus")
    pop = to_province(pop, lv).set_index(["year", "code"])["value"].reindex(grid)
    if pop.isna().any():
        bad = pop[pop.isna()].reset_index().groupby("year").size()
        raise SystemExit(f"Nüfus eksik (yıl -> il sayısı):\n{bad}")

    gdp, lv = load(args.gdp, "province", "GSYH")
    gdp = to_province(gdp, lv).set_index(["year", "code"])["value"].reindex(grid)
    imputed = gdp.isna()
    gdp = gdp.groupby(level="code").ffill()
    if gdp.isna().any():
        raise SystemExit("GSYH baş yıllarda eksik (önceki yıl yok) — --years aralığını kontrol edin.")
    if imputed.any():
        print(f"  GSYH: {sorted(imputed[imputed].index.get_level_values('year').unique())} "
              f"son yayımlanan yılla dolduruldu (gdp_imputed = 1)")

    une, lv = load(args.unemployment, args.unemployment_level, "işsizlik")
    une = to_province(une, lv).set_index(["year", "code"])["value"].reindex(grid)
    if une.isna().any():
        yrs = sorted(une[une.isna()].index.get_level_values("year").unique())
        print(f"  UYARI işsizlik: {yrs} yıllarında eksik -> önceki yılla dolduruldu")
        une = une.groupby(level="code").ffill().groupby(level="code").bfill()

    out = pd.DataFrame({
        "population": pop.round().astype("int64"),
        "gdp_pc": gdp.round(0).astype("int64"),
        "gdp_imputed": imputed.astype(int),
        "unemployment": une.round(1),
    }).reset_index()
    out.to_csv(args.out, index=False, encoding="utf-8")
    print(f"{args.out} yazıldı: {len(out)} satır ({len(years)} yıl x 81 il), işsizlik düzeyi: {lv}")
    tot = out.groupby("year").population.sum()
    print("Türkiye nüfusu (kontrol):", {y: f"{v:,}" for y, v in tot.iloc[[0, -1]].items()})


if __name__ == "__main__":
    main()
