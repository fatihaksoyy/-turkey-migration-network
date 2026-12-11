"""Sentetik MEDAS benzeri dosyalarla uçtan uca test (gerçek veri gerekmez).

Çalıştırma:  python tests/test_pipeline.py
- 2011: matris düzeni Excel (başlık satırları, BÜYÜK HARF, 'K.MARAŞ'/'AFYON' kısaltmaları,
        'Toplam' satır/sütunu, köşegende öz-döngü)
- 2012: uzun düzen CSV (birleştirilmiş hücreler boş, '1.234' binlik ayraç, '-' = 0,
        bazı sıfır satırları hiç yok)
- KGM benzeri üçgen mesafe matrisi + haversine yedeği
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from common import CODE_TO_NAME, CODES, match_province  # noqa: E402
import build_distances  # noqa: E402
import clean_edges  # noqa: E402

rng = np.random.default_rng(0)


def tr_upper(s: str) -> str:
    return s.replace("i", "İ").replace("ı", "I").upper()


def truth(year: int) -> pd.DataFrame:
    pop = rng.lognormal(13, 1, 81)
    rows = []
    for i, s in enumerate(CODES):
        for j, d in enumerate(CODES):
            if s != d:
                lam = pop[i] * pop[j] / 1e10
                rows.append((year, s, d, int(rng.poisson(lam)) if rng.random() > 0.15 else 0))
    return pd.DataFrame(rows, columns=["year", "src_code", "dst_code", "flow"])


def write_matrix_xlsx(t: pd.DataFrame, path: Path) -> None:
    m = t.pivot(index="src_code", columns="dst_code", values="flow").reindex(index=CODES, columns=CODES)
    for c in CODES:
        m.loc[c, c] = 999  # öz-döngü: atılmalı
    label = {c: tr_upper(CODE_TO_NAME[c]) for c in CODES}
    label[46], label[3] = "K.MARAŞ", "AFYON"
    m.index = [label[c] for c in CODES]
    m.columns = [label[c] for c in CODES]
    m["Toplam"] = m.sum(axis=1)
    m.loc["Toplam"] = m.sum(axis=0)
    m = m.reset_index().rename(columns={"index": "Önceki ikamet ili"})
    with pd.ExcelWriter(path) as w:
        pd.DataFrame([["İllere göre iller arası göç, 2011"], ["Kaynak: TÜİK"]]).to_excel(
            w, header=False, index=False)
        m.to_excel(w, startrow=3, index=False)


def write_long_csv(t: pd.DataFrame, path: Path) -> None:
    t = t[(t.flow > 0) | (rng.random(len(t)) > 0.5)]  # sıfırların yarısı yok
    lines = ["İç göç istatistikleri;;;", ";;;", "Yıl;Verdiği il;Aldığı il;Göç eden nüfus"]
    prev = (None, None)
    for r in t.itertuples():
        yr = str(r.year) if r.year != prev[0] else ""
        src = CODE_TO_NAME[r.src_code] if (r.year, r.src_code) != prev else ""
        fl = "-" if r.flow == 0 else f"{r.flow:,}".replace(",", ".")
        lines.append(f"{yr};{src};{CODE_TO_NAME[r.dst_code]};{fl}")
        prev = (r.year, r.src_code)
    lines.append(";Toplam;;123.456")
    path.write_text("\n".join(lines), encoding="utf-8-sig")


def write_medas_xlsx(frames, path: Path) -> None:
    """Gerçek MEDAS XLS düzeni: üstte başlıklar, 'Göç Alan:İl' sütunları, 'İl-plaka' satırları,
    yıllar aynı sayfada alt alta, yıl yalnızca bloğun ilk satırında."""
    rows = [["", "Sütunlar"] + [""] * 81,
            ["Satırlar", "", "İller Arası Aldığı Göç Bilgileri"] + [""] * 80,
            ["", ""] + [f"Göç Alan:{CODE_TO_NAME[c]}" for c in CODES]]
    for t in frames:
        m = t.pivot(index="src_code", columns="dst_code", values="flow").reindex(index=CODES, columns=CODES).fillna(0)
        for i, s in enumerate(CODES):
            rows.append([str(t.year.iat[0]) if i == 0 else "", f"{CODE_TO_NAME[s]}-{s}"] + list(m.loc[s]))
    pd.DataFrame(rows).to_excel(path, header=False, index=False)


def test_medas_layout(tmp_path: Path) -> None:
    t20, t22 = truth(2020), truth(2022)
    path = tmp_path / "medas_stacked.xlsx"
    write_medas_xlsx([t20, t22], path)
    out = tmp_path / "edges_medas.csv"
    clean_edges.main([str(path), "--out", str(out)])
    got = pd.read_csv(out)
    exp = pd.concat([t20, t22]).sort_values(["year", "src_code", "dst_code"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, exp, check_dtype=False)
    print("✓ gerçek MEDAS düzeni (alt alta yıllar, 'Göç Alan:' başlıkları) doğru")


def test_names() -> None:
    cases = {"ADANA": 1, "Afyon": 3, "AFYONKARAHİSAR": 3, "İÇEL": 33, "K.Maraş": 46, "IĞDIR": 76,
             "KIRKLARELİ": 39, "Şanlıurfa": 63, "İstanbul(34)": 34, "01-Adana": 1, "Toplam": None}
    for k, v in cases.items():
        assert match_province(k) == v, (k, match_province(k), v)
    assert all(match_province(tr_upper(n)) == c for c, n in CODE_TO_NAME.items())
    print("✓ il adı eşleme")


def test_edges(tmp_path: Path) -> None:
    raw = tmp_path / "medas"
    raw.mkdir()
    t11, t12 = truth(2011), truth(2012)
    write_matrix_xlsx(t11, raw / "goc_2011.xlsx")
    write_long_csv(t12, raw / "parti2.csv")
    out = tmp_path / "edges.csv"
    clean_edges.main([str(raw / "*"), "--out", str(out)])

    got = pd.read_csv(out)
    exp = pd.concat([t11, t12]).sort_values(["year", "src_code", "dst_code"]).reset_index(drop=True)
    assert len(got) == 2 * 6480, len(got)
    pd.testing.assert_frame_equal(got.reset_index(drop=True), exp, check_dtype=False)
    print("✓ matris + uzun düzen -> edges.csv birebir doğru")

    r = subprocess.run([sys.executable, str(SRC / "qc.py"), "--edges", str(out),
                        "--reference", str(out), "--report", str(tmp_path / "qc.md")],
                       capture_output=True, text=True, encoding="utf-8")
    assert "❌" not in r.stdout.split("## provinces")[0], r.stdout  # edges kontrolleri geçmeli
    print("✓ qc.py edges kontrolleri geçti")


def test_distances(tmp_path: Path) -> None:
    h = build_distances.haversine().set_index(["src_code", "dst_code"])["dist_km"]
    assert 330 < h[(34, 6)] < 370, h[(34, 6)]  # İstanbul–Ankara kuş uçuşu ~350 km
    arr = h.unstack().reindex(index=CODES, columns=CODES).round().to_numpy(copy=True)
    arr[np.triu_indices(81)] = np.nan  # yalnızca alt üçgen dolu
    names = [CODE_TO_NAME[c] for c in CODES]
    d = pd.DataFrame(arr, index=names, columns=names)
    path = tmp_path / "kgm.xlsx"
    d.reset_index().rename(columns={"index": "İl"}).to_excel(path, index=False)
    k = build_distances.from_kgm(path)
    k = k[k.src_code != k.dst_code].set_index(["src_code", "dst_code"])["dist_km"]
    assert len(k) == 6480 and k.notna().all()
    assert k[(6, 34)] == k[(34, 6)]
    print("✓ KGM üçgen matris simetrik tamamlandı, haversine yedeği makul")


def test_nodes(tmp_path: Path) -> None:
    from common import provinces_df
    prov = provinces_df()
    years = list(range(2020, 2026))
    pop = {(y, c): 100_000 + 1000 * c + y for y in years for c in CODES}
    gdp = {(y, c): 50_000 + 500 * c + 10 * y for y in years[:-1] for c in CODES}  # 2025 yok
    nuts = sorted(prov.nuts2.unique())
    une = {(y, n): 5 + i / 10 + (y - 2020) for y in years[:-1] for i, n in enumerate(nuts)}  # 2025 yok

    # nüfus: MEDAS uzun düzeni (yıl yalnızca bloğun ilk satırında, 'Adana-1' etiketleri)
    rows = [["", "", "Toplam nüfus"]]
    for y in years:
        for i, c in enumerate(CODES):
            rows.append([str(y) if i == 0 else "", f"{CODE_TO_NAME[c]}-{c}", pop[y, c]])
    pd.DataFrame(rows).to_excel(tmp_path / "nufus.xlsx", header=False, index=False)
    # GSYH: geniş düzen (yıllar sütunlarda), Türkçe binlik ayraç metin olarak
    g = pd.DataFrame([[CODE_TO_NAME[c]] + [f"{gdp[y, c]:,}".replace(",", ".") for y in years[:-1]]
                      for c in CODES], columns=["İl"] + years[:-1])
    g.to_excel(tmp_path / "gsyh.xlsx", index=False)
    # işsizlik: NUTS-2 düzeyi, 'TR62-Adana, Mersin' gibi etiketler
    rows = [["Yıl", "İBBS-2", "İşsizlik oranı (%)"]]
    for y in years[:-1]:
        for i, n in enumerate(nuts):
            rows.append([y if i == 0 else None, f"{n}-Bölge", str(une[y, n]).replace(".", ",")])
    pd.DataFrame(rows).to_csv(tmp_path / "issizlik.csv", header=False, index=False, sep=";")

    out = tmp_path / "nodes.csv"
    r = subprocess.run([sys.executable, str(SRC / "build_nodes.py"),
                        "--population", str(tmp_path / "nufus.xlsx"), "--gdp", str(tmp_path / "gsyh.xlsx"),
                        "--unemployment", str(tmp_path / "issizlik.csv"), "--years", "2020-2025",
                        "--out", str(out)], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout + r.stderr
    n = pd.read_csv(out).merge(prov[["code", "nuts2"]], on="code")
    assert list(n.columns[:6]) == ["year", "code", "population", "gdp_pc", "gdp_imputed", "unemployment"]
    assert len(n) == 6 * 81
    assert all(n.population == [pop[y, c] for y, c in zip(n.year, n.code)])
    last = n[n.year == 2025]
    assert (last.gdp_imputed == 1).all() and (n[n.year < 2025].gdp_imputed == 0).all()
    assert all(last.gdp_pc.to_numpy() == [gdp[2024, c] for c in last.code])
    assert all(n[n.year == 2022].unemployment.round(1).to_numpy() ==
               [round(une[2022, k], 1) for k in n[n.year == 2022].nuts2])
    print("✓ nodes.csv: uzun/geniş düzen, NUTS-2 işsizlik, 2025 GSYH taşıma doğru")


def test_medas_transposed() -> None:
    """Gerçek MEDAS GSYH/işsizlik çıktısı: iller başlık satırında, yıllar satırlarda."""
    from build_nodes import parse_panel
    head = [None, None, None] + [f"{CODE_TO_NAME[c]}-{c}" for c in CODES]
    rows = [[None, None, None, "Sütunlar"] + [None] * 80, ["Satırlar", None, None] + head[3:],
            [None] * 84, [None] * 84]
    for i, y in enumerate([2023.0, 2024.0]):
        rows.append(["Kişi Başına GSYH" if i == 0 else None, "TL ve Cari Fiyatlarla" if i == 0 else None, y]
                    + [1000 * c + int(y) for c in CODES])
    df = parse_panel(pd.DataFrame(rows), "province")
    assert len(df) == 2 * 81 and set(df.year) == {2023, 2024}
    assert (df.value == 1000 * df.key + df.year).all()
    une = pd.DataFrame([[None, None, None, "Adana, Mersin-TR62", "Ankara-TR51", "İstanbul-TR10"],
                        ["İşsizlik Oranı (%)", "1. (15+)", 2014.0, 10.7, 11.5, 12.0]])
    u = parse_panel(une, "nuts2")
    assert dict(zip(u.key, u.value)) == {"TR62": 10.7, "TR51": 11.5, "TR10": 12.0}
    print("✓ MEDAS devrik düzen (il/bölge sütunda, yıl satırda) doğru okunuyor")


if __name__ == "__main__":
    test_names()
    with tempfile.TemporaryDirectory() as d:
        test_edges(Path(d))
        test_medas_layout(Path(d))
        test_distances(Path(d))
        test_nodes(Path(d))
    test_medas_transposed()
    print("\nTüm testler geçti.")
