"""A5: data/edges.csv (ve varsa provinces/distances) kalite kontrolü.

Kontroller: sütunlar, her yıl 81 il ve 6480 çift, öz-döngü yok, tekrar yok, akış >= 0 tamsayı,
yıllık toplamların TÜİK bülten rakamlarıyla karşılaştırılması, isteğe bağlı referans CSV
(ör. Gürsoy & Badur 2008-2020) ile çift düzeyinde karşılaştırma. Rapor: data/qc_report.md

Kullanım:
  python src/qc.py
  python src/qc.py --reference data/raw/gursoy_badur_long.csv
Referans CSV aynı sütunları taşımalı: year, src_code, dst_code, flow
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from common import CODES, DATA, N_PAIRS

# TÜİK iç göç bültenlerinde açıklanan iller arası göç eden toplam kişi.
# 2021-2022: TÜİK bülteninden aktaran haberlerle teyit edildi (2022, MEDAS verimizle birebir tuttu).
# 2023-2025: Plan v3'te basından aktarıldı -> bülten PDF'leriyle teyit edilecek.
TUIK_TOTALS = {2021: 2_777_797, 2022: 2_791_156, 2023: 3_450_953, 2024: 2_682_673,
               2025: 2_475_019}
TOLERANCE = 0.001  # %0,1


class Report:
    def __init__(self):
        self.lines, self.failed = [], 0

    def check(self, ok: bool, msg: str):
        self.lines.append(f"- {'✅' if ok else '❌'} {msg}")
        self.failed += not ok

    def info(self, msg: str):
        self.lines.append(msg)


def check_edges(e: pd.DataFrame, rep: Report) -> None:
    rep.info("## edges.csv")
    cols = ["year", "src_code", "dst_code", "flow"]
    rep.check(list(e.columns) == cols, f"sütunlar {cols}")
    if list(e.columns) != cols:
        return
    years = sorted(e["year"].unique())
    rep.check(years == list(range(years[0], years[-1] + 1)), f"yıllar kesintisiz: {years[0]}–{years[-1]} ({len(years)} yıl)")
    per_year = e.groupby("year").size()
    rep.check((per_year == N_PAIRS).all(), f"her yıl {N_PAIRS} çift" +
              ("" if (per_year == N_PAIRS).all() else f" — sapanlar: {per_year[per_year != N_PAIRS].to_dict()}"))
    nodes = e.groupby("year").apply(lambda d: set(d.src_code) | set(d.dst_code), include_groups=False)
    rep.check(all(s == set(CODES) for s in nodes), "her yıl 81 il (plaka 1–81)")
    rep.check(not (e.src_code == e.dst_code).any(), "öz-döngü yok")
    rep.check(not e.duplicated(["year", "src_code", "dst_code"]).any(), "tekrar eden (yıl, çift) yok")
    rep.check(bool((e.flow >= 0).all()) and pd.api.types.is_integer_dtype(e.flow), "akış negatif olmayan tamsayı")

    rep.info("\n### Yıllık özet\n")
    s = e.groupby("year").agg(toplam=("flow", "sum"), sifir_orani=("flow", lambda f: (f == 0).mean()),
                              en_buyuk=("flow", "max"))
    rep.info("| yıl | toplam | TÜİK | fark | sıfır oranı | en büyük akış |\n|---|---|---|---|---|---|")
    for y, r in s.iterrows():
        ref = TUIK_TOTALS.get(y)
        diff = "" if ref is None else f"{(r.toplam - ref) / ref:+.3%}"
        rep.info(f"| {y} | {r.toplam:,.0f} | {'' if ref is None else f'{ref:,}'} | {diff} | {r.sifir_orani:.1%} | {r.en_buyuk:,.0f} |")
    for y, ref in TUIK_TOTALS.items():
        if y in s.index:
            rep.check(abs(s.at[y, "toplam"] - ref) / ref <= TOLERANCE,
                      f"{y} toplamı TÜİK rakamıyla tutuyor (±%{TOLERANCE * 100:.1f})")

    top = e.loc[e.groupby("year")["flow"].idxmax()].tail(3)
    rep.info("\nSon yılların en büyük akışları: " +
             "; ".join(f"{r.year}: {r.src_code}→{r.dst_code} = {r.flow:,}" for r in top.itertuples()))


def check_reference(e: pd.DataFrame, ref: pd.DataFrame, rep: Report) -> None:
    rep.info("\n## Referans veriyle karşılaştırma")
    m = e.merge(ref, on=["year", "src_code", "dst_code"], suffixes=("", "_ref"))
    if m.empty:
        rep.check(False, "ortak yıl yok")
        return
    for y, d in m.groupby("year"):
        diff = (d.flow != d.flow_ref).sum()
        rep.check(diff == 0, f"{y}: {len(d)} çiftin {diff} tanesi farklı "
                             f"(toplam fark {(d.flow - d.flow_ref).abs().sum():,})")


def check_side_files(rep: Report) -> None:
    p = DATA / "provinces.csv"
    if p.exists():
        pr = pd.read_csv(p)
        rep.info("\n## provinces.csv")
        rep.check(len(pr) == 81 and set(pr.code) == set(CODES), "81 il")
        rep.check(pr.quake_flag.sum() == 11 and pr.quake_ext_flag.sum() == 17, "deprem bayrakları 11 / 17")
    d = DATA / "distances.csv"
    if d.exists():
        dist = pd.read_csv(d)
        rep.info("\n## distances.csv")
        rep.check(len(dist) == N_PAIRS and dist.dist_km.notna().all() and (dist.dist_km > 0).all(),
                  f"{N_PAIRS} çift, hepsi pozitif")
        if "adjacent" in dist:
            m = dist.merge(dist, left_on=["src_code", "dst_code"], right_on=["dst_code", "src_code"])
            rep.check((m.adjacent_x == m.adjacent_y).all() and (m.dist_km_x == m.dist_km_y).all(),
                      f"mesafe ve komşuluk simetrik ({int(dist.adjacent.sum()) // 2} komşu çift)")
    n = DATA / "nodes.csv"
    if n.exists():
        nodes = pd.read_csv(n)
        rep.info("\n## nodes.csv")
        cols = ["year", "code", "population", "gdp_pc", "gdp_imputed", "unemployment"]
        rep.check(list(nodes.columns) == cols, f"sütunlar {cols}")
        rep.check((nodes.groupby("year").code.nunique() == 81).all() and not nodes.isna().any().any(),
                  "her yıl 81 il, eksik değer yok")
        tot = nodes.groupby("year").population.sum()
        rep.check(tot.between(70e6, 90e6).all(), f"Türkiye nüfusu makul aralıkta ({tot.min():,.0f}–{tot.max():,.0f})")
        rep.check(nodes.unemployment.between(0, 40).all(), "işsizlik oranı %0–40 aralığında")
        imp = sorted(nodes.loc[nodes.gdp_imputed == 1, "year"].unique())
        rep.info(f"GSYH taşınan yıllar: {imp or 'yok'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edges", default=str(DATA / "edges.csv"))
    ap.add_argument("--reference")
    ap.add_argument("--report", default=str(DATA / "qc_report.md"))
    args = ap.parse_args()

    e = pd.read_csv(args.edges)
    rep = Report()
    rep.info(f"# Kalite kontrol raporu\n\nDosya: `{Path(args.edges).name}`, {len(e):,} satır\n")
    check_edges(e, rep)
    if args.reference:
        check_reference(e, pd.read_csv(args.reference), rep)
    check_side_files(rep)
    rep.info(f"\n**Sonuç: {'GEÇTİ' if rep.failed == 0 else f'{rep.failed} kontrol başarısız'}**")

    text = "\n".join(rep.lines)
    Path(args.report).write_text(text, encoding="utf-8")
    print(text)
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
