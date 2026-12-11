# Veri sözlüğü ve dosya sözleşmeleri

**Sahibi:** R1 (Fatih Aksoy) · **Durum:** şemalar kilitli (8 Ara 2026) · Sütun adı değişikliği gruba sorulmadan yapılmaz.

Ortak kurallar:
- Anahtar her yerde **plaka kodu** (`code`, `src_code`, `dst_code`: 1–81 tamsayı). İl adı yalnızca `provinces.csv`'de.
- Tüm dosyalar **UTF-8 CSV**, virgül ayraçlı, başlık satırlı, ondalık ayracı nokta.
- `year` = göçün gerçekleştiği yıl (TÜİK ADNKS yılı).
- Kaynak gösterimi: *"Kaynak: TÜİK, İç Göç İstatistikleri"*.

## Dosyalar

| Dosya | Sahibi → Kullanan | Sütunlar | Satır |
|---|---|---|---|
| `data/edges.csv` | R1 → herkes | `year, src_code, dst_code, flow` | 6480 / yıl |
| `data/provinces.csv` | R1 → herkes | `code, name, nuts1, nuts2, quake_flag, quake_ext_flag` | 81 |
| `data/nodes.csv` | R1 → R3, R4 | `year, code, population, gdp_pc, gdp_imputed, unemployment` | 81 / yıl |
| `data/distances.csv` | R1 → R3, R4 | `src_code, dst_code, dist_km, adjacent` | 6480 |
| `features/node_metrics.csv` | R2, R3 → R4, R5 | `year, code, in_str, out_str, net_mig, pagerank, betweenness, closeness, in_deg_bb, out_deg_bb, clustering_bb, comm_leiden, comm_louvain_sym` | 81 / yıl |
| `features/pair_metrics.csv` | R2 → R4 | `year, src_code, dst_code, in_backbone, cosine_sim, reciprocity` | 6480 / yıl |
| `results/predictions.csv` | R4 → R5 | `model_id, algo, split, year, src_code, dst_code, y_true_log, y_pred_log, y_pred_flow` | — |

### edges.csv
- `src_code` = önceki ikamet ili (göç **veren**), `dst_code` = şimdiki ikamet ili (göç **alan**).
- `flow` = o yıl src'den dst'ye adres değiştiren kişi sayısı (tamsayı ≥ 0).
- Her yıl **81 × 80 = 6480** yönlü çift; **sıfırlar açıkça yazılı**; öz-döngü (u = u) **yok**.
- Yıllık `flow` toplamı TÜİK bültenindeki "iller arası göç eden nüfus" ile tutmalı (`src/qc.py` kontrol eder).

### provinces.csv
- `nuts1` (TR1…TRC, 12 bölge), `nuts2` (TR10…TRC3, 26 bölge).
- `quake_flag` = 1: 6 Şubat 2023 depremleri sonrası genel hayata etkili afet bölgesi ilan edilen **11 il**:
  Adana, Adıyaman, Diyarbakır, Elazığ, Gaziantep, Hatay, Kahramanmaraş, Kilis, Malatya, Osmaniye, Şanlıurfa.
- `quake_ext_flag` = 1: yukarıdaki 11 il **+** 3 Nisan 2023'te bazı yerleşimleri afet bölgesine eklenen 6 il
  (Bingöl, Kayseri, Mardin, Niğde, Tunceli, Batman) = **17 il** (duyarlılık analizi için üst küme).

### nodes.csv
- `population`: yıl sonu ADNKS nüfusu. `gdp_pc`: kişi başı il GSYH (TL, cari fiyatlarla, 2009 bazlı seri).
  MEDAS'ta 2025 dahil yayımlanmış; bir yıl eksik kalırsa son yılın değeri taşınır ve `gdp_imputed = 1` olur.
  Cari TL olduğu için 2021 sonrası enflasyonla hızla büyür (Adana: 2021'de 59.850, 2025'te 488.175).
  Modelde log alınıp yıl sabit etkisiyle ya da yıl içi göreli değer (il / Türkiye ortalaması) olarak kullanılmalı.
- `unemployment`: işsizlik oranı (%, 15+ yaş). TÜİK'in bölgesel serisi 2014'te başlıyor ve yalnızca 2022–2025
  il düzeyinde var; tutarlılık için her yıl NUTS-2 değeri kullanılır (il, kendi bölgesinin değerini alır).
  **2008–2013 için veri yok, 2014 değeri geriye taşındı**; bu yıllarda işsizlik sabit sayılmalı ya da
  modelden çıkarılmalı.

### node_metrics.csv
- `in_deg_bb`, `out_deg_bb`: ilin backbone ağındaki gelen / giden kenar sayısı (ağırlıksız derece).
  Ham ağ neredeyse tam olduğundan derece yalnızca backbone'da anlamlı.
- `clustering_bb`: backbone üzerinde yönlü, ağırlıksız kümelenme katsayısı (`nx.clustering`, 0–1).
- Hesap: `src/metrics.py` (R2). Backbone: `features/backbone_edges.csv`, `in_backbone = 1` olan kenarlar.

### distances.csv
- KGM il merkezleri arası karayolu mesafesi (km), simetrik. KGM tablosu alınamazsa yedek olarak il merkezi
  koordinatlarından kuş uçuşu mesafe (`--haversine`) kullanılır; bu durumda raporda belirtilmelidir.
- `adjacent` = 1: iki ilin kara sınırı ortak (gravity modelindeki komşuluk değişkeni; 198 komşu çift,
  iki yönde 396 satır). Liste `src/common.py` içinde; il sınırı shapefile'ı ile `--shapefile` seçeneğiyle teyit edilir.

## Şema değişiklikleri
| Tarih | Dosya | Değişiklik |
|---|---|---|
| 10 Ara 2026 | `results/predictions.csv` | `y_pred_flow` sütunu eklendi (gruba haber verildi) |
| 11 Ara 2026 | `data/distances.csv` | `adjacent` sütunu eklendi (R4'ün `features.py`'si bekliyordu) |
| 11 Ara 2026 | `features/node_metrics.csv` | `in_deg_bb`, `out_deg_bb`, `clustering_bb` sütunları sözleşmeye eklendi (R2 zaten üretiyordu) |

### predictions.csv
- `y_pred_flow`: ham ölçek düzeltmesi yapılmış tahmini kişi sayısı.
  Formül: `y_pred_flow = max(S · exp(y_pred_log) − 1, 0)`.
  `S`, model başına 2021–22 doğrulama yıllarında gözlenen ve tahmin edilen toplamları eşitleyen çarpan
  (`results/smearing.csv`). Naif ve PPML'de `S = 1`. Yuvarlanmaz; negatifler 0'a kırpılır.
- Ham sayıyla yapılan her hesap (toplamlar, CPC, aşırı göç) `y_pred_flow` ile yapılmalı.
- Ayrıntılar: `results/README.md`.

## Klasörler
```
data/raw/medas/   MEDAS'tan indirilen ham dosyalar (dokunulmaz, elle düzeltilmez)
data/raw/kgm/     KGM il-il mesafe Excel'i
data/raw/nodes/   nüfus, GSYH, işsizlik ham tabloları
data/             temiz, sözleşmeye uygun CSV'ler
features/ results/ notebooks/  diğer rollerin çıktıları
src/              betikler     tests/  sentetik veriyle testler
```

## Üretme adımları
```
pip install -r requirements.txt
python src/make_provinces.py                              # provinces.csv
python src/clean_edges.py "data/raw/medas/*"              # edges.csv  (A2)
python src/build_distances.py --kgm data/raw/kgm/ilmesafe.xlsx   # distances.csv (A4)
python src/build_nodes.py --population data/raw/nodes/population_2008_2025.xls \
    --gdp data/raw/nodes/gdp_pc_2007_2025.xls --unemployment data/raw/nodes/unemployment_nuts2_2014_2025.xls  # nodes.csv (A3)
python src/qc.py                                          # data/qc_report.md (A5)
python tests/test_pipeline.py                             # betik testleri
```
`clean_edges.py` MEDAS çıktısının matris ya da uzun düzende olduğunu kendisi anlar. Tanımadığı il etiketi
görürse durur ve listeyi yazar; gerekirse `src/common.py` içindeki `_ALIASES` tablosuna eklenir.

## Teyit bekleyenler
- [x] MEDAS dışa aktarım düzeni (göç, nüfus, GSYH, işsizlik gerçek dosyalarda denendi)
- [x] TÜİK yıllık toplamları 2021–2025 (MEDAS verisiyle birebir tutuyor)
- [ ] Gürsoy & Badur 2008–2020 CSV'si ile çapraz kontrol (`qc.py --reference`)
