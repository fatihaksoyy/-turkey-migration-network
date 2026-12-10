# Tahmin Modelleri ve Ablasyon (taslak)

*Sorumlu: Ayşe Nur Çetin (R4). Durum: yöntem kısmı yazıldı; sonuçlar gerçek veri gelince doldurulacak (14–16 Ara). Köşeli parantezli `[...]` yerler boş.*

## 1. Amaç

Bu bölümde iki soruya yanıt arıyoruz. Birincisi, il çiftleri arasındaki yıllık göç akışı bir önceki yılın verisiyle ne kadar iyi tahmin edilebilir? İkincisi, ağ yapısından türetilen öznitelikler (merkezilikler, backbone, benzerlik, topluluklar) klasik gravity modelinin ve geçmiş akışın ötesinde bilgi taşıyor mu? İkinci soru, hocamızın "t−1 yılındaki kenar ağırlığı ağ metriklerini gölgelemesin; geçmiş akışlı ve geçmiş akışsız modelleri kıyaslayın" önerisine doğrudan karşılık geliyor.

## 2. Veri ve öznitelik tablosu (C1)

Her satır bir yıl (t) ve sıralı bir il çifti (i → j). 81 il için yılda 81 × 80 = 6.480 çift var. 2009–2025 hedef yılları için tablo yaklaşık 110 bin satırdan oluşuyor. Sıfır akışlar tabloda açıkça yer alıyor.

**Hedefler**
- `y_log = log(1 + w_t)`: akış düzeyi (naif, M0–M3).
- `y_change = log(1 + w_t) − log(1 + w_{t−1})`: akıştaki değişim (M4). Tahmin, `log(1 + w_{t−1})` ile toplanarak düzey ölçeğine geri çevrilir. Böylece tüm modeller aynı ölçekte karşılaştırılır.

**Öznitelik grupları.** Tümü t−1 yılından alınır; tek istisna, iki yıl önceki akış olan `lag2`.

| Grup | Öznitelikler | Kaynak |
|---|---|---|
| Gravity | log nüfus (i, j), log mesafe, komşuluk, log kişi başı GSYH (i, j), NUTS-2 işsizlik (i, j), önceki yıl şok bayrağı | nodes.csv, distances.csv |
| Ağ | i ve j için: giriş/çıkış gücü, net göç, PageRank, betweenness, closeness, backbone giriş/çıkış derecesi, backbone kümelenme katsayısı; çift için: backbone'da olma, kosinüs benzerliği, karşılıklılık, aynı Leiden topluluğu | node_metrics.csv, pair_metrics.csv (Ömer, Ramazan) |
| Geçmiş akış | log(1 + w_{t−1}), log(1 + w_{t−2}), ters yöndeki akış log(1 + w_{t−1}(j → i)) | edges.csv |

Ağ metriklerinin hangi graf üzerinde hesaplandığı ilgili bölümde anlatılıyor. Strength ve PageRank tam ağırlıklı ağdan, yol tabanlı metrikler disparity filter backbone'undan hesaplanıyor.

**Önceki yıl şok bayrağı.** 2021 (t−1 = 2020, pandemi) ve 2024 (t−1 = 2023, deprem) için 1 değerini alır. Böylece model, gecikmeli özniteliklerin olağan dışı bir yıldan geldiğini bilir.

**Veri sızıntısına karşı önlemler**
- t yılının hiçbir bilgisi özniteliklere girmez. Tüm düğüm, çift ve ağ öznitelikleri t−1 ağından birleştirilir. Kodda `check_no_leakage` fonksiyonu gecikmeli akışın gerçekten t−1 yılına ait olduğunu doğrular.
- Eksik değerler yalnızca eğitim yıllarının medyanıyla doldurulur (RF için; XGBoost eksik değeri kendisi işler).
- Modellerde il veya çift kimliği öznitelik olarak kullanılmaz.
- Deprem bayrakları modele girmez; yalnızca hata analizinde gruplama için kullanılır (C5, C6).

## 3. Zaman bölmeleri

| Aşama | Eğitim | Değerlendirme | Kullanım |
|---|---|---|---|
| Ayar | 2009–2019 | 2021–2022 (doğrulama) | Hiperparametre seçimi |
| Yeniden eğitim | 2009–2019 + 2021–2022 | – | Seçilen parametrelerle |
| Test | – | 2024–2025 | Raporlanan başarım |
| Şok yılı 2020 | – | 2020 (ayar modeliyle) | "Pandemi olmasaydı" beklentisi |
| Şok yılı 2023 | – | 2023 (yeniden eğitilmiş modelle) | "Deprem olmasaydı" beklentisi (C5) |

Başvuru belgesindeki tasarıma uygun olarak 2020 (pandemi) ve 2023 (deprem) şok yılı sayılır ve hiçbir aşamada hedef yıl olarak eğitime girmez. Bu yıllar yalnızca bir sonraki yılın girdisi (t−1) olarak kullanılır; 2021 ve 2024 satırlarındaki "önceki yıl şok" bayrağı bunu modele bildirir.

İki şok yılı için de model, olağan yılların örüntüleriyle bir "beklenen" akış üretir. 2020 tahmini yalnızca 2019'a kadar eğitilmiş modelden gelir, yani gelecekteki hiçbir yılı görmez. Gözlenen ile beklenen arasındaki fark, 2023 için aşırı göçün temelidir (Paglino, 2024); 2020 için de pandeminin etkisini gösterir.

**Duyarlılık analizi.** 2020'nin olağan bir yıl gibi eğitime katıldığı alternatif de çalıştırılır (`--include-2020`). İki sonuç benzer çıkarsa bulgular bu tasarım seçimine bağlı değildir.

## 4. Modeller ve ablasyon tasarımı (C3, C4)

| Model | Öznitelikler | Hedef | Algoritma |
|---|---|---|---|
| Naif | ŵ_t = w_{t−1} | – | – |
| M0 | Gravity | düzey | PPML (Poisson GLM), XGBoost, RF |
| M1 | Gravity + ağ | düzey | XGBoost, RF |
| M2 | Gravity + geçmiş akış | düzey | XGBoost, RF |
| M3 | Gravity + ağ + geçmiş akış | düzey | XGBoost, RF |
| M4 | Gravity + ağ | değişim | XGBoost, RF |

**Ağın katkısı nasıl okunur?**
- M1 ile M0: geçmiş akış yokken ağ öznitelikleri gravity'ye ne ekliyor?
- M4 ile naif: akıştaki değişimi ağ yapısı açıklayabiliyor mu?
- M3 ile M2: geçmiş akış zaten varken ağ hâlâ bir şey ekliyor mu? Hocamızın uyarısı tam olarak bu karşılaştırmayla ilgili.

**Gravity tabanı.** Sıfır akışlar log-doğrusal OLS'yi yanlı hale getirdiği için taban model olarak PPML kullanılır (Santos Silva & Tenreyro yaklaşımı; statsmodels GLM Poisson). Ramazan'ın C2 gravity sonuçlarıyla çapraz kontrol edilecek.

**Hiperparametre ayarı.**
- XGBoost: ağaç derinliği {4, 6, 8} × öğrenme oranı {0,05; 0,1}; ağaç sayısı doğrulama hatasına göre erken durdurmayla belirlenir.
- RF: yaprak başına en az örnek {2, 10} × öznitelik oranı {0,33; 0,6}; 300 ağaç.
- Seçim ölçütü: doğrulama yıllarında log ölçekte RMSE.

**Ham ölçeğe dönüş düzeltmesi.** XGBoost ve RF, log(1 + w) üzerinde eğitildiği için log ölçekte ortalamayı tahmin eder. Bu tahmin üstel fonksiyonla sayıya geri çevrildiğinde gerçek ortalamanın altında kalır (Jensen eşitsizliği; *retransformation bias*). Sahte veride bu etki, normal yıllarda bile toplamların %12–24 düşük çıkmasına yol açtı. Düzeltme için her modele doğrulama yıllarında (2021–22) bir çarpan hesaplanır:

S = Σ(1 + w) / Σ exp(ŷ),  ŵ = S · exp(ŷ) − 1

Bu, Duan (1983) *smearing* yaklaşımından esinlenen, toplamlar oranıyla bir kalibrasyondur. Duan'ın yöntemiyle aynı değildir: Duan eğitim artıklarının üstelinin ortalamasını kullanır; burada ise doğrulama yıllarındaki gözlenen ve tahmin edilen toplamlar oranlanır. Çarpan, doğrulama yıllarında tahmin edilen ve gözlenen toplamları eşitler. Eğitim yılları yerine doğrulama yılları kullanılır, çünkü ağaç modelleri eğitim yıllarına aşırı uyum gösterir ve orada hata olduğundan küçük görünür. PPML doğrudan sayıyı modellediği, naif taban da zaten bir sayı olduğu için bu ikisine düzeltme uygulanmaz.

Düzeltilmiş sayı `predictions.csv` dosyasında `y_pred_flow` sütunundadır. Ham ölçekteki bütün hesaplar (CPC, en büyük %5 MAE, toplamlar, C5 aşırı göç) bu sütunla yapılır. Log ölçekteki metrikler (RMSE, MAE, R², Spearman) düzeltmeden etkilenmez. Düzeltilmeseydi 2023'teki "beklenen" akış düşük kalır ve aşırı göç olduğundan büyük görünürdü.

## 5. Değerlendirme metrikleri

- **RMSE, MAE ve R²**, log(1 + w) ölçeğinde: genel hata ve açıklanan varyans oranı.
- **CPC** (Common Part of Commuters), ham ölçekte: 2·Σ min(T, T̂) / (ΣT + ΣT̂). Akış tahmininde standart metrik; 1 değeri mükemmel tahmini gösterir.
- **Spearman ρ**: yıl içinde çiftlerin sıralamasının ne kadar doğru tahmin edildiği (yılların ortalaması).
- **En büyük %5 çiftte ham ölçekte MAE**: büyük akışlardaki mutlak hata (ör. İstanbul bağlantıları).
- **Toplam oranı** (Σŵ / Σw): tahmin edilen toplamın gözlenen toplama oranı; ham ölçekteki yanlılığın kontrolü.

Ham ölçekteki metrikler (CPC, en büyük %5 MAE, toplam oranı) düzeltilmiş sayı `y_pred_flow` ile hesaplanır.

## 6. Bulgular

*[Gerçek veri gelince doldurulacak: ablasyon tablosu (test 2024–25), doğrulama skorları, SHAP grafikleri.]*

Tablo X. Ablasyon sonuçları (test, 2024–2025)

| Model | Algoritma | RMSE (log) | MAE (log) | R² (log) | CPC | Spearman ρ | En büyük %5 MAE |
|---|---|---|---|---|---|---|---|
| Naif | – | [..] | [..] | [..] | [..] | [..] | [..] |
| M0 | PPML | [..] | | | | | |
| M0 | XGBoost | [..] | | | | | |
| M1 | XGBoost | [..] | | | | | |
| M2 | XGBoost | [..] | | | | | |
| M3 | XGBoost | [..] | | | | | |
| M4 | XGBoost | [..] | | | | | |

Şekil X. M1 ve M3 XGBoost modelleri için SHAP özet grafiği (test 2024–25).

**Yorum için kontrol listesi**
- [ ] Geçmiş akış (M2) naif tabanı geçebiliyor mu? Göç akışlarında w_{t−1} çok güçlü bir taban.
- [ ] M3'te SHAP önem sıralamasında `lag1_log` baskın mı? Ağ öznitelikleri ikinci planda mı kalıyor? (Sahte veriyle yapılan denemede bu belirgin şekilde görüldü.)
- [ ] M1 > M0 farkı anlamlı mı? Hangi ağ öznitelikleri öne çıkıyor (PageRank, backbone üyeliği, kosinüs benzerliği)?
- [ ] 2024 test yılında (t−1 = 2023) hatalar büyüyor mu? Bu, Nazlı'nın C6 hata analizine bağlanacak.
- [ ] 2020'li ve 2020'siz eğitim (duyarlılık analizi) benzer sonuç veriyor mu?
- [ ] Betweenness çoğu ilde 0 olduğu için önemi düşük çıkabilir (Ömer'in notu).

## 7. Sınırlılıklar

- Kayıt verisi gerçek taşınmayı tam yansıtmayabilir (adres güncellemeyen depremzedeler, geçici taşınma).
- 2025 için GSYH henüz yayımlanmadığından bir yıl gecikmeli değer kullanılır. Zaten tüm öznitelikler t−1 yılından alınıyor.
- 2021–22 doğrulama yılları hem hiperparametre seçimi ve erken durdurma hem de ham ölçek çarpanı için kullanılıyor. Bu nedenle doğrulama skorları biraz iyimserdir (toplam oranı orada tanım gereği 1'dir); başarım için 2024–25 test skorları esas alınmalıdır.
- Test dönemi yalnızca iki yıldan oluşuyor ve ikisi de deprem sonrası olağan dışı yıllar. Bu nedenle sonuçlar "normal" yıllara doğrudan genellenemez; doğrulama yıllarının (2021–22) skorları da birlikte raporlanmalı.

## Kaynaklar (bu bölümde atıf yapılanlar)

- Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. *Journal of the American Statistical Association*, 78(383), 605–610.
- Robinson, C., & Dilkina, B. (2018). A machine learning approach to modeling human migration. *COMPASS '18*.
- Paglino, E. (2024). Excess migration after tropical storms. *Population and Environment*.
- Santos Silva, J. M. C., & Tenreyro, S. (2006). The log of gravity. *The Review of Economics and Statistics*, 88(4), 641–658. *(Plan kaynakçasında yok; Nazlı'ya eklemesi söylenmeli.)*
- Zipf, G. K. (1946). The P1P2/D hypothesis. *American Sociological Review*, 11(6).
- Serrano, M. Á., Boguñá, M., & Vespignani, A. (2009). *PNAS*, 106(16).
