"""Ortak yardımcılar: il tablosu, il adı -> plaka kodu eşleme, ham tablo okuma.

Tüm betikler (clean_edges, build_distances, qc, make_provinces) bu modülü kullanır.
Anahtar her yerde plaka kodudur (1..81).
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

for _stream in (sys.stdout, sys.stderr):  # Windows konsolunda Türkçe karakter / emoji
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# (plaka, ad, NUTS-2, enlem, boylam)  -- koordinatlar il merkezinin yaklaşık konumu,
# yalnızca KGM mesafe tablosu yoksa yedek (kuş uçuşu) mesafe için kullanılır.
_PROVINCES = [
    (1, "Adana", "TR62", 37.00, 35.32),
    (2, "Adıyaman", "TRC1", 37.76, 38.28),
    (3, "Afyonkarahisar", "TR33", 38.76, 30.54),
    (4, "Ağrı", "TRA2", 39.72, 43.05),
    (5, "Amasya", "TR83", 40.65, 35.83),
    (6, "Ankara", "TR51", 39.93, 32.86),
    (7, "Antalya", "TR61", 36.90, 30.70),
    (8, "Artvin", "TR90", 41.18, 41.82),
    (9, "Aydın", "TR32", 37.85, 27.84),
    (10, "Balıkesir", "TR22", 39.65, 27.88),
    (11, "Bilecik", "TR41", 40.14, 29.98),
    (12, "Bingöl", "TRB1", 38.88, 40.50),
    (13, "Bitlis", "TRB2", 38.40, 42.11),
    (14, "Bolu", "TR42", 40.73, 31.61),
    (15, "Burdur", "TR61", 37.72, 30.29),
    (16, "Bursa", "TR41", 40.19, 29.06),
    (17, "Çanakkale", "TR22", 40.15, 26.41),
    (18, "Çankırı", "TR82", 40.60, 33.62),
    (19, "Çorum", "TR83", 40.55, 34.95),
    (20, "Denizli", "TR32", 37.78, 29.09),
    (21, "Diyarbakır", "TRC2", 37.91, 40.22),
    (22, "Edirne", "TR21", 41.68, 26.56),
    (23, "Elazığ", "TRB1", 38.67, 39.22),
    (24, "Erzincan", "TRA1", 39.75, 39.49),
    (25, "Erzurum", "TRA1", 39.90, 41.27),
    (26, "Eskişehir", "TR41", 39.78, 30.52),
    (27, "Gaziantep", "TRC1", 37.07, 37.38),
    (28, "Giresun", "TR90", 40.91, 38.39),
    (29, "Gümüşhane", "TR90", 40.46, 39.48),
    (30, "Hakkari", "TRB2", 37.58, 43.74),
    (31, "Hatay", "TR63", 36.20, 36.16),
    (32, "Isparta", "TR61", 37.76, 30.55),
    (33, "Mersin", "TR62", 36.81, 34.64),
    (34, "İstanbul", "TR10", 41.01, 28.98),
    (35, "İzmir", "TR31", 38.42, 27.14),
    (36, "Kars", "TRA2", 40.60, 43.10),
    (37, "Kastamonu", "TR82", 41.38, 33.78),
    (38, "Kayseri", "TR72", 38.73, 35.49),
    (39, "Kırklareli", "TR21", 41.73, 27.22),
    (40, "Kırşehir", "TR71", 39.15, 34.16),
    (41, "Kocaeli", "TR42", 40.77, 29.92),
    (42, "Konya", "TR52", 37.87, 32.48),
    (43, "Kütahya", "TR33", 39.42, 29.98),
    (44, "Malatya", "TRB1", 38.35, 38.31),
    (45, "Manisa", "TR33", 38.61, 27.43),
    (46, "Kahramanmaraş", "TR63", 37.58, 36.94),
    (47, "Mardin", "TRC3", 37.31, 40.74),
    (48, "Muğla", "TR32", 37.22, 28.36),
    (49, "Muş", "TRB2", 38.74, 41.49),
    (50, "Nevşehir", "TR71", 38.62, 34.71),
    (51, "Niğde", "TR71", 37.97, 34.68),
    (52, "Ordu", "TR90", 40.98, 37.88),
    (53, "Rize", "TR90", 41.02, 40.52),
    (54, "Sakarya", "TR42", 40.78, 30.40),
    (55, "Samsun", "TR83", 41.29, 36.33),
    (56, "Siirt", "TRC3", 37.93, 41.94),
    (57, "Sinop", "TR82", 42.03, 35.15),
    (58, "Sivas", "TR72", 39.75, 37.02),
    (59, "Tekirdağ", "TR21", 40.98, 27.51),
    (60, "Tokat", "TR83", 40.31, 36.55),
    (61, "Trabzon", "TR90", 41.00, 39.72),
    (62, "Tunceli", "TRB1", 39.11, 39.55),
    (63, "Şanlıurfa", "TRC2", 37.16, 38.79),
    (64, "Uşak", "TR33", 38.68, 29.41),
    (65, "Van", "TRB2", 38.49, 43.38),
    (66, "Yozgat", "TR72", 39.82, 34.81),
    (67, "Zonguldak", "TR81", 41.45, 31.79),
    (68, "Aksaray", "TR71", 38.37, 34.03),
    (69, "Bayburt", "TRA1", 40.26, 40.23),
    (70, "Karaman", "TR52", 37.18, 33.22),
    (71, "Kırıkkale", "TR71", 39.85, 33.51),
    (72, "Batman", "TRC3", 37.88, 41.13),
    (73, "Şırnak", "TRC3", 37.52, 42.46),
    (74, "Bartın", "TR81", 41.64, 32.34),
    (75, "Ardahan", "TRA2", 41.11, 42.70),
    (76, "Iğdır", "TRA2", 39.92, 44.04),
    (77, "Yalova", "TR42", 40.65, 29.27),
    (78, "Karabük", "TR81", 41.20, 32.62),
    (79, "Kilis", "TRC1", 36.72, 37.12),
    (80, "Osmaniye", "TR63", 37.07, 36.25),
    (81, "Düzce", "TR42", 40.84, 31.16),
]

# 6 Şubat 2023 depremleri: genel hayata etkili afet bölgesi ilan edilen 11 il.
QUAKE_11 = {1, 2, 21, 23, 27, 31, 44, 46, 63, 79, 80}
# 3 Nisan 2023'te (AFAD) bazı yerleşimleri afet bölgesine eklenen 6 il:
# Bingöl, Kayseri, Mardin, Niğde, Tunceli, Batman.
QUAKE_EXT_6 = {12, 38, 47, 51, 62, 72}

# Kara sınırı olan komşu iller (gravity modelindeki "komşuluk" değişkeni için).
# Elle derlendi; il sınırı shapefile'ı ile teyit: python src/build_distances.py ... --shapefile <dosya>
_NEIGHBORS = {
    1: [33, 51, 38, 46, 80, 31], 2: [44, 46, 27, 63, 21], 3: [64, 43, 26, 42, 32, 15, 20],
    4: [36, 76, 65, 13, 49, 25], 5: [55, 60, 66, 19], 6: [18, 71, 40, 68, 42, 26, 14],
    7: [48, 15, 32, 42, 70, 33], 8: [53, 25, 75], 9: [35, 45, 20, 48],
    10: [17, 16, 43, 45, 35], 11: [16, 54, 14, 26, 43], 12: [25, 49, 21, 23, 62, 24],
    13: [49, 65, 56, 72, 4], 14: [81, 67, 78, 18, 6, 26, 11, 54], 15: [20, 3, 32, 7, 48],
    16: [10, 43, 11, 54, 41, 77], 17: [10, 22, 59], 18: [78, 37, 19, 71, 6, 14],
    19: [37, 57, 55, 5, 66, 71, 18], 20: [9, 45, 64, 3, 15, 48],
    21: [12, 49, 72, 47, 63, 2, 44, 23], 22: [39, 59, 17], 23: [62, 12, 21, 44, 24],
    24: [25, 69, 29, 28, 58, 44, 23, 62, 12], 25: [8, 75, 36, 4, 49, 12, 24, 69, 53],
    26: [11, 14, 6, 42, 3, 43], 27: [46, 2, 63, 79, 31, 80], 28: [52, 58, 24, 29, 61],
    29: [61, 28, 24, 69], 30: [65, 73], 31: [1, 80, 27], 32: [3, 42, 7, 15],
    33: [7, 70, 42, 51, 1], 34: [41, 59, 39], 35: [10, 45, 9], 36: [75, 25, 4, 76],
    37: [57, 19, 18, 78, 74], 38: [58, 46, 1, 51, 50, 66], 39: [22, 59, 34],
    40: [71, 66, 50, 68, 6], 41: [34, 54, 16, 77], 42: [6, 68, 51, 33, 70, 7, 32, 3, 26],
    43: [16, 11, 26, 3, 64, 45, 10], 44: [58, 24, 23, 21, 2, 46], 45: [35, 10, 43, 64, 20, 9],
    46: [38, 58, 44, 2, 27, 80, 1], 47: [63, 21, 72, 56, 73], 48: [9, 20, 15, 7],
    49: [12, 25, 4, 13, 72, 21], 50: [40, 66, 38, 51, 68], 51: [50, 38, 1, 33, 42, 68],
    52: [55, 60, 58, 28], 53: [61, 25, 8], 54: [41, 11, 14, 81, 16], 55: [57, 19, 5, 60, 52],
    56: [13, 72, 47, 73, 65], 57: [37, 19, 55], 58: [60, 52, 28, 24, 44, 46, 38, 66],
    59: [34, 39, 22, 17], 60: [55, 52, 58, 66, 5], 61: [53, 69, 29, 28], 62: [24, 12, 23],
    63: [27, 2, 21, 47], 64: [45, 43, 3, 20], 65: [4, 13, 56, 73, 30],
    66: [19, 5, 60, 58, 38, 50, 40, 71], 67: [74, 78, 14, 81], 68: [6, 40, 50, 51, 42],
    69: [61, 29, 24, 25], 70: [42, 33, 7], 71: [18, 19, 66, 40, 6], 72: [21, 49, 13, 56, 47],
    73: [56, 65, 30, 47], 74: [67, 78, 37], 75: [8, 25, 36], 76: [36, 4], 77: [41, 16],
    78: [74, 37, 18, 14, 67], 79: [27], 80: [1, 46, 27, 31], 81: [67, 14, 54],
}

CODES = [p[0] for p in _PROVINCES]
N_PROVINCES = 81
N_PAIRS = N_PROVINCES * (N_PROVINCES - 1)  # 6480 yönlü çift (u=u yok)


def provinces_df() -> pd.DataFrame:
    """data/provinces.csv sözleşmesi: code, name, nuts1, nuts2, quake_flag, quake_ext_flag.

    quake_ext_flag = 11 + 6 = 17 il (duyarlılık analizi için üst küme).
    """
    df = pd.DataFrame(
        [(c, n, n2[:3], n2) for c, n, n2, _, _ in _PROVINCES],
        columns=["code", "name", "nuts1", "nuts2"],
    )
    df["quake_flag"] = df["code"].isin(QUAKE_11).astype(int)
    df["quake_ext_flag"] = df["code"].isin(QUAKE_11 | QUAKE_EXT_6).astype(int)
    return df


def adjacency_pairs() -> set[tuple[int, int]]:
    """Komşu il çiftleri (iki yön de). Liste simetrik değilse hata verir."""
    pairs = {(a, b) for a, nb in _NEIGHBORS.items() for b in nb}
    asym = sorted((a, b) for a, b in pairs if (b, a) not in pairs)
    if asym:
        raise ValueError(f"Komşuluk listesi simetrik değil: {asym}")
    return pairs


def centers_df() -> pd.DataFrame:
    return pd.DataFrame(
        [(c, lat, lon) for c, _, _, lat, lon in _PROVINCES], columns=["code", "lat", "lon"]
    )


# ---------------------------------------------------------------- ad eşleme
_UPPER_TR = str.maketrans({"İ": "i", "I": "ı"})


def norm(text) -> str:
    """Türkçe büyük/küçük harf ve aksan farklarını yok sayan anahtar: 'K.MARAŞ' -> 'kmaras'."""
    s = str(text).translate(_UPPER_TR).lower().replace("ı", "i")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"[^a-z]", "", s)


_ALIASES = {
    "afyon": 3, "icel": 33, "kmaras": 46, "maras": 46, "urfa": 63, "antep": 27,
    "izmit": 41, "adapazari": 54, "antakya": 31, "dersim": 62, "kirikale": 71,
}
_NAME_TO_CODE = {norm(n): c for c, n, *_ in _PROVINCES} | _ALIASES
CODE_TO_NAME = {c: n for c, n, *_ in _PROVINCES}

# Toplam/başlık satırları gibi il olmayan ama tabloda görülebilecek etiketler.
IGNORABLE = {
    "", "nan", "toplam", "total", "geneltoplam", "turkiye", "turkey", "yurtdisi",
    "bilinmeyen", "diger", "il", "iller", "province", "provinces", "satirlar", "sutunlar",
    "yabanciulke", "duzey", "yil", "ilplakano", "iladi",
}


def match_province(label) -> int | None:
    """Etiketi plaka koduna çevirir; bulamazsa None. 'Adana(1)', '01-Adana', 'ADANA' hepsi -> 1."""
    if label is None or (isinstance(label, float) and pd.isna(label)):
        return None
    s = str(label).strip()
    code = _NAME_TO_CODE.get(norm(s))
    if code is None and ":" in s:  # MEDAS sütun başlığı: 'Göç Alan:Adana'
        code = _NAME_TO_CODE.get(norm(s.rsplit(":", 1)[1]))
    if code is not None:
        return code
    m = re.search(r"\((\d{1,2})\)", s)  # yalnızca ad tanınmazsa parantez içindeki kod
    if m and 1 <= int(m.group(1)) <= 81:
        return int(m.group(1))
    if "(" in s:  # KGM: 'KOCAELİ (İZMİT)' -> parantezden önceki ad
        return _NAME_TO_CODE.get(norm(s.split("(", 1)[0]))
    return None


def is_ignorable(label) -> bool:
    return norm(label) in IGNORABLE


# ---------------------------------------------------------------- tablo okuma
def read_raw(path: Path, sheet=0) -> pd.DataFrame:
    """CSV/Excel dosyasını başlık varsaymadan, tüm hücreler metin/nesne olarak okur."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)
    for enc in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            return pd.read_csv(path, header=None, dtype=object, sep=None,
                               engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Okunamadı: {path}")


def to_number(x) -> float:
    """'1.234' (TR binlik), '1,234', '-', boş -> sayı. TÜİK'te '-' sıfır demektir."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return 0.0
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace(" ", "").replace(" ", "")
    if s in {"", "-", "–", "—", "..", "."}:
        return 0.0
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):  # binlik ayraçlı tamsayı
        s = re.sub(r"[.,]", "", s)
    else:
        s = s.replace(",", ".")
    return float(s)


def year_from_text(text) -> int | None:
    m = re.search(r"(20[0-3]\d)", str(text))
    return int(m.group(1)) if m else None
