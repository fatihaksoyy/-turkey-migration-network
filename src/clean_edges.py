"""A2: MEDAS ham dosyalarını data/edges.csv'ye çevirir.

Çıktı sözleşmesi: year, src_code, dst_code, flow
  - her yıl 81x80 = 6480 yönlü çift, sıfırlar açıkça yazılı, u=u (öz-döngü) yok
  - src = önceki ikamet ili (göç veren), dst = şimdiki ikamet ili (göç alan)

İki ham düzeni otomatik tanır:
  * matris : satırlarda bir il listesi, sütunlarda bir il listesi (yıl başına bir sayfa/dosya)
  * uzun   : her satır (yıl, veren il, alan il, kişi sayısı); birleştirilmiş hücreler ileri doldurulur

Kullanım örnekleri:
  python src/clean_edges.py data/raw/medas/*.xlsx
  python src/clean_edges.py data/raw/medas/2023.xlsx --format matrix --rows src --year 2023
  python src/clean_edges.py data/raw/medas/parti1.csv --src-col "Verdiği il" --dst-col "Aldığı il"
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

from common import (
    CODES, DATA, N_PAIRS, is_ignorable, match_province, norm, read_raw, to_number,
    year_from_text,
)

SRC_KEYS = ["verdigi", "veren", "onceki", "geldigi", "cikis", "origin", "from", "kaynak"]
DST_KEYS = ["aldigi", "alan", "simdiki", "gittigi", "varis", "destination", "hedef"]
YEAR_KEYS = ["yil", "year", "donem"]
FLOW_KEYS = ["sayi", "kisi", "flow", "value", "deger", "migrant", "adet", "goc"]


class ParseError(Exception):
    pass


# ------------------------------------------------------------------ matris düzeni
def _matrix_header(raw: pd.DataFrame, min_hits: int = 70):
    for r in range(min(60, len(raw))):
        codes = {match_province(v) for v in raw.iloc[r]} - {None}
        if len(codes) >= min_hits:
            return r
    return None


def parse_matrix(raw: pd.DataFrame, rows_role: str):
    """Matris -> (src, dst, flow). rows_role='src' ise satırlar göç veren il."""
    hr = _matrix_header(raw)
    if hr is None:
        raise ParseError("matris başlık satırı bulunamadı")
    body = raw.iloc[hr + 1:]
    label_col = max(range(raw.shape[1]),
                    key=lambda c: len({match_province(v) for v in body.iloc[:, c]} - {None}))
    if len({match_province(v) for v in body.iloc[:, label_col]} - {None}) < 70:
        raise ParseError("matrisin il satırları bulunamadı")

    # MEDAS birden fazla yılı aynı sayfada alt alta koyar: il sütununun solunda, yalnızca her
    # bloğun ilk satırında yıl yazan bir sütun olur -> ileri doldurulur.
    year_col = None
    for c in range(label_col):
        vals = body.iloc[:, c].dropna()
        if len(vals) and vals.map(lambda v: year_from_text(v) is not None
                                  and len(str(v).strip()) <= 6).all():
            year_col = c
    years = (body.iloc[:, year_col].map(lambda v: year_from_text(v) if pd.notna(v) else None)
             .ffill() if year_col is not None else pd.Series(None, index=body.index))

    col_codes = {c: match_province(raw.iat[hr, c]) for c in range(raw.shape[1])
                 if c not in (label_col, year_col)}
    unmatched = {str(raw.iat[hr, c]) for c, code in col_codes.items()
                 if code is None and not is_ignorable(raw.iat[hr, c])}
    recs = []
    for r in range(hr + 1, len(raw)):
        lab = raw.iat[r, label_col]
        rc = match_province(lab)
        if rc is None:
            if not is_ignorable(lab):
                unmatched.add(str(lab))
            continue
        yr = years.iat[r - hr - 1]
        for c, cc in col_codes.items():
            if cc is not None:
                recs.append((yr, rc, cc, to_number(raw.iat[r, c])))
    df = pd.DataFrame(recs, columns=["year", "row", "col", "flow"])
    if rows_role == "src":
        df = df.rename(columns={"row": "src_code", "col": "dst_code"})
    else:
        df = df.rename(columns={"row": "dst_code", "col": "src_code"})
    title = " ".join(str(v) for v in raw.iloc[:hr].to_numpy().ravel() if pd.notna(v))
    return df[["year", "src_code", "dst_code", "flow"]], unmatched, title


# ------------------------------------------------------------------ uzun düzen
def _pick(cells, keys, override, taken):
    if override:
        for i, v in enumerate(cells):
            if norm(v) == norm(override):
                return i
        raise ParseError(f"sütun bulunamadı: {override!r}")
    for key in keys:
        for i, v in enumerate(cells):
            if i not in taken and key in norm(v):
                return i
    return None


def parse_long(raw: pd.DataFrame, args):
    for r in range(min(40, len(raw))):
        cells = list(raw.iloc[r])
        taken: set[int] = set()
        try:
            src = _pick(cells, SRC_KEYS, args.src_col, taken)
            if src is not None:
                taken.add(src)
            dst = _pick(cells, DST_KEYS, args.dst_col, taken)
        except ParseError:
            continue
        if src is None or dst is None:
            continue
        taken.add(dst)
        yr = _pick(cells, YEAR_KEYS, args.year_col, taken)
        if yr is not None:
            taken.add(yr)
        flow = _pick(cells, FLOW_KEYS, args.flow_col, taken)
        if flow is None:  # anahtar kelime yoksa: kalan ilk sayısal sütun
            body = raw.iloc[r + 1:]
            for i in range(raw.shape[1]):
                if i not in taken and pd.to_numeric(body.iloc[:, i], errors="coerce").notna().mean() > 0.8:
                    flow = i
                    break
        if flow is None:
            raise ParseError("akış (kişi sayısı) sütunu bulunamadı; --flow-col verin")
        break
    else:
        raise ParseError("uzun düzen başlığı bulunamadı (veren/alan il sütunları)")

    body = raw.iloc[r + 1:].copy()
    keep = [c for c in (yr, src, dst) if c is not None]
    body.iloc[:, keep] = body.iloc[:, keep].ffill()  # birleştirilmiş hücreler
    out = pd.DataFrame({
        "year": body.iloc[:, yr].map(year_from_text) if yr is not None else None,
        "src_code": body.iloc[:, src].map(match_province),
        "dst_code": body.iloc[:, dst].map(match_province),
        "flow": body.iloc[:, flow],
    })
    bad = out["src_code"].isna() | out["dst_code"].isna()
    unmatched = set()
    for col, i in (("src_code", src), ("dst_code", dst)):
        labels = body.iloc[:, i][out[col].isna()]
        unmatched |= {str(v) for v in labels.unique() if not is_ignorable(v)}
    out = out[~bad].copy()
    out["flow"] = out["flow"].map(to_number)
    title = " ".join(str(v) for v in raw.iloc[:r].to_numpy().ravel() if pd.notna(v))
    return out, unmatched, title


# ------------------------------------------------------------------ dosya / sayfa
def parse_sheet(raw, args, path: Path, sheet_name):
    fmt = args.format
    if fmt == "auto":
        fmt = "matrix" if _matrix_header(raw) is not None else "long"
    if fmt == "matrix":
        df, unmatched, title = parse_matrix(raw, args.rows)
    else:
        df, unmatched, title = parse_long(raw, args)

    if df["year"].isna().any():
        year = (args.year or year_from_text(path.stem) or year_from_text(sheet_name)
                or year_from_text(title))
        if year is None:
            raise ParseError("yıl belirlenemedi; --year verin ya da dosya adına yılı yazın")
        df["year"] = df["year"].fillna(year)
    return fmt, df, unmatched


def load_all(paths, args):
    frames, all_unmatched = [], {}
    for path in paths:
        if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
            with pd.ExcelFile(path) as xf:
                sheets = xf.sheet_names
        else:
            sheets = [0]
        for sh in sheets:
            raw = read_raw(path, sheet=sh)
            if raw.dropna(how="all").empty:
                continue
            try:
                fmt, df, unmatched = parse_sheet(raw, args, path, sh)
            except ParseError as e:
                print(f"  ! {path.name} [{sh}]: atlandı ({e})")
                continue
            yrs = sorted(int(y) for y in df["year"].unique())
            print(f"  {path.name} [{sh}]: {fmt}, {len(df):,} satır, yıllar {yrs}")
            frames.append(df)
            if unmatched:
                all_unmatched[f"{path.name}[{sh}]"] = sorted(unmatched)
    if not frames:
        raise SystemExit("Hiçbir dosyadan veri okunamadı.")
    return pd.concat(frames, ignore_index=True), all_unmatched


def finalize(df: pd.DataFrame, years=None) -> pd.DataFrame:
    df = df.astype({"year": int, "src_code": int, "dst_code": int, "flow": float})
    if years:
        df = df[df["year"].between(*years)]

    # Aynı (yıl, çift) birden fazla partide geldiyse: aynı değerse tekilleştir, değilse hata.
    g = df.groupby(["year", "src_code", "dst_code"])["flow"]
    conflict = g.nunique()
    conflict = conflict[conflict > 1]
    if len(conflict):
        raise SystemExit(f"Çelişkili tekrar eden kayıt: {len(conflict)} çift, örn.\n{conflict.head()}")
    df = df.drop_duplicates(["year", "src_code", "dst_code"])

    loops = df["src_code"] == df["dst_code"]
    if loops.any():
        print(f"  öz-döngü atıldı: {loops.sum()} satır (toplam {df.loc[loops, 'flow'].sum():,.0f} kişi)")
    df = df[~loops]

    if (df["flow"] < 0).any():
        raise SystemExit("Negatif akış var — kaynak dosyayı kontrol edin.")
    if not (df["flow"] == df["flow"].round()).all():
        raise SystemExit("Tamsayı olmayan akış var — sütun seçimi yanlış olabilir.")

    full = pd.MultiIndex.from_tuples(
        [(y, s, d) for y in sorted(df["year"].unique()) for s in CODES for d in CODES if s != d],
        names=["year", "src_code", "dst_code"],
    )
    present = df.groupby("year").size()
    out = (df.set_index(["year", "src_code", "dst_code"])["flow"]
             .reindex(full, fill_value=0).astype("int64").reset_index())
    for y, n in present.items():
        if n < N_PAIRS:
            note = "  <-- ÇOK EKSİK, ayrıştırmayı kontrol edin" if n < N_PAIRS / 2 else ""
            print(f"  {y}: {N_PAIRS - n} eksik çift 0 ile dolduruldu{note}")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="ham MEDAS dosyaları (glob desteklenir)")
    ap.add_argument("--out", default=str(DATA / "edges.csv"))
    ap.add_argument("--format", choices=["auto", "matrix", "long"], default="auto")
    ap.add_argument("--rows", choices=["src", "dst"], default="src",
                    help="matris düzeninde satırlar: src=önceki ikamet (veren), dst=şimdiki ikamet (alan)")
    ap.add_argument("--year", type=int)
    ap.add_argument("--years", help="yalnızca bu aralık, örn. 2008-2025")
    ap.add_argument("--src-col"); ap.add_argument("--dst-col")
    ap.add_argument("--year-col"); ap.add_argument("--flow-col")
    ap.add_argument("--allow-unmatched", action="store_true",
                    help="tanınmayan il etiketleri olsa da devam et")
    args = ap.parse_args(argv)

    paths = sorted({Path(p) for pat in args.inputs for p in (glob.glob(pat) or [pat])})
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"Dosya yok: {missing}")
    print(f"{len(paths)} dosya okunuyor...")
    df, unmatched = load_all(paths, args)

    if unmatched:
        print("\nTanınmayan etiketler (il adı eşleme tablosuna eklenmeli mi?):")
        for k, v in unmatched.items():
            print(f"  {k}: {v[:15]}{' ...' if len(v) > 15 else ''}")
        if not args.allow_unmatched:
            raise SystemExit("Durduruldu. Etiketler il değilse --allow-unmatched ile tekrar çalıştırın.")

    years = tuple(int(x) for x in args.years.split("-")) if args.years else None
    out = finalize(df, years)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8")
    tot = out.groupby("year")["flow"].sum()
    print(f"\n{args.out} yazıldı: {len(out):,} satır")
    print("Yıllık toplam göç (TÜİK bülteniyle karşılaştırın):")
    print(tot.map("{:,.0f}".format).to_string())


if __name__ == "__main__":
    sys.exit(main())
