# results/ – ML çıktıları (R4, Ayşe Nur)

Üreten: `python src/models.py`. Anahtar plaka kodu, hepsi UTF-8 CSV.

## predictions.csv (R4 → R5)

Plan v3'teki kilitli şemaya **bir sütun eklendi: `y_pred_flow`**. Diğer sütunların adı ve anlamı değişmedi.

| Sütun | Açıklama |
|---|---|
| `model_id` | `naive`, `M0`, `M1`, `M2`, `M3`, `M4` |
| `algo` | `naive`, `ppml`, `xgb`, `rf` |
| `split` | `val` (2021–22), `test` (2024–25), `shock2020`, `shock2023` |
| `year` | tahmin edilen yıl t |
| `src_code`, `dst_code` | çıkış ve varış ilinin plaka kodu |
| `y_true_log` | log(1 + gözlenen akış) |
| `y_pred_log` | log(1 + tahmin); log ölçekteki metrikler (RMSE, MAE, R², Spearman) bununla |
| **`y_pred_flow`** | **YENİ.** Ham ölçek düzeltmesi yapılmış tahmini kişi sayısı. Ham ölçekteki her hesap (toplamlar, CPC, en büyük %5 MAE, C5 aşırı göç) bununla yapılmalı. |

**Neden `y_pred_flow`?** Log ölçekte eğitilen XGBoost ve RF tahminleri `expm1(y_pred_log)` ile sayıya çevrilince toplamları düşük tahmin ediyor (sahte veride normal yıllarda %12–24). Bunun için model başına, 2021–22 doğrulama yıllarında toplamları eşitleyen bir çarpan hesaplanıyor: Duan (1983) yaklaşımından esinlenen, toplamlar oranıyla bir kalibrasyon.

```
S = Σ(1 + w) / Σ exp(y_pred_log)        (val yılları, model başına)
y_pred_flow = max(S · exp(y_pred_log) − 1, 0)
```

PPML ve naif taban zaten sayı tahmin ettiği için onlarda S = 1, yani `y_pred_flow = expm1(y_pred_log)`.

**Hangi model hangi yılı tahmin ediyor?**
- `val` ve `shock2020`: 2009–2019 ile eğitilen ayar modeli.
- `test` ve `shock2023`: 2009–2019 + 2021–22 ile yeniden eğitilen model.
- 2020 ve 2023 hiçbir zaman eğitim hedefi değil.

## Diğer dosyalar

| Dosya | İçerik |
|---|---|
| `ablation.csv` | model × algo × split: `rmse_log`, `mae_log`, `r2_log`, `spearman` (log ölçek); `cpc`, `mae_top5_raw`, `total_ratio` (`y_pred_flow` ile) |
| `smearing.csv` | model başına çarpan S |
| `best_params.json` | doğrulamada seçilen hiperparametreler |
| `shap_importance.csv` | M1 ve M3 XGBoost için ortalama \|SHAP\| (test 2024–25) |

## Duyarlılık çalıştırmaları (ayrı klasörler)

Ana `predictions.csv` yalnızca `naive`, `M0`–`M4` içerir; duyarlılık çalıştırmaları aynı model adlarıyla **ayrı klasöre** yazılır (Nazlı'nın C5/C6 kodu yeni model adı beklemez).

| Klasör | Komut | Ne ölçer |
|---|---|---|
| `results/inc2020/` | `--include-2020` | 2020 normal yıl gibi eğitime girerse |
| `results/no_backbone/` | `--models M1 M4 --drop in_backbone` | `in_backbone` geçen yılın akışını dolaylı taşıyor; M1'in M0'a üstünlüğü onsuz da kalıyor mu |

`best_params.json` içindeki `_dropped_features` hangi özniteliklerin çıkarıldığını kaydeder.

Not: 2021–22 hem hiperparametre seçimi hem de çarpan için kullanıldığından `val` skorları biraz iyimserdir; başarım için `test` skorları esas alınmalı.
