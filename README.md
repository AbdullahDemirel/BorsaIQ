<img src="screenshots/borsaiq-banner.png" alt="BorsaIQ tanıtım bannerı" width="100%">

*Banner üzerindeki grafik ve fiyat değişimleri temsilidir.*

# BorsaIQ

BorsaIQ, altı finansal varlığın tarihsel davranışını inceleyen akademik bir veri madenciliği projesidir. Veri hazırlamadan sınıflandırma ve nihai teste kadar bütün araştırma akışı Google Colab üzerinde yürütüldü. Sonuçlar tarayıcıda çalışan bir finans terminalinde incelenebilir.

[Araştırma ve mimari](#araştırma-ve-mimari) · [Nihai test](#nihai-test) · [Ekran galerisi](#ekran-görüntüleri) · [Colab'da çalıştırma](#google-colabda-çalıştırma)

| Kapsam | Sonuç |
|---|---:|
| Tarihsel fiyat gözlemi | 35.667 |
| Varlık | Altın, gümüş, Brent, WTI, USD/TRY ve EUR/TRY |
| Son tarihsel fiyat gözlemi | 11 Aralık 2026 |
| Sınıflandırma karşılaştırması | 8 algoritma × 6 varlık = 48 deney |
| Nihai model / ayrılmış test gözlemi | 6 / 5.347 |
| Colab sistem kontrolleri | 103/103 başarılı, 4 bilimsel uyarı |

## Araştırma ve mimari

`Kaynak dosyalar → Temizleme ve özellikler → EDA, Apriori ve kümeleme → Kronolojik doğrulama → Nihai test → Finans terminali`

- **Veri hazırlama** — Tarih ve değer kontrolleri, varlık bazlı özellik mühendisliği, farklı frekanstaki ekonomik ve jeopolitik göstergelerin zaman uyumlu birleştirilmesi.
- **Keşifsel analiz** — Pearson ve Spearman korelasyonları, FED faiz rejimleri, günlük ve aylık jeopolitik risk karşılaştırmaları.
- **Veri madenciliği** — Apriori ile destek, güven ve lift. K-Means ve Single Linkage ile küme davranışı ve Silhouette incelemesi. Regresyon deneyleri ayrı bir araştırma koludur.
- **Sınıflandırma** — ID3, C4.5, Gini, Twoing, KNN, Logistic Regression, Random Forest ve XGBoost. Tahmin hedefi bir sonraki mevcut fiyat gözleminin **yükseliş, sabit veya düşüş** sınıfıdır.

Araştırma kodu Python 3.13 ve Google Colab üzerinde pandas, NumPy, SciPy, scikit-learn, XGBoost, Matplotlib ve Seaborn kullanır. Model serileştirmesinde joblib ve cloudpickle kullanılır. Notebook önceki Gradio ve Plotly denemelerini de içerir. Nihai terminal HTML, CSS, JavaScript ve Canvas ile çalışır.

Spring Boot, FastAPI, React ve PostgreSQL çalışmaları erken web entegrasyonu kaynaklarıdır. Bu servislerin birlikte çalışması ve PostgreSQL'e tahmin kaydı uçtan uca doğrulanmadı. Tamamlanan araştırma akışı ve 103 Colab kontrolü bu web bileşenlerinin entegrasyon kapsamına girmez.

## Veri kaynakları ve erişim

| Kaynak | Kullanım |
|---|---|
| Aethereal Commodity Prices | Altın, gümüş, Brent ve WTI vadeli işlem fiyatları |
| TCMB EVDS | USD/TRY ve EUR/TRY döviz alış serileri |
| FRED | CPIAUCSL, FEDFUNDS ve DTWEXBGS |
| Caldara–Iacoviello GPR | Günlük ve aylık jeopolitik risk serileri |
| Kaggle tarihsel kur arşivi | Kur karşılaştırması için yardımcı kaynak |

Kaynakların erişim, atıf ve yeniden dağıtım şartları farklıdır. Akademik kullanım, yeniden dağıtım iznini kendiliğinden sağlamaz. Ham ve işlenmiş veriler, ayrıntılı raporlar, eğitilmiş ağırlıklar ve fiyat verisi gömülü terminal çıktıları dağıtım paketine dahil edilmez. KNN artefaktları eğitim örneklerini içerebilir.

## Doğrulama sonuçları

Her algoritma için altı varlığın ortalaması. Sıra, doğrulama Makro F1 değerine göre verilmiştir.

| Algoritma | Deney | Doğruluk | Dengeli doğruluk | Makro F1 |
|---|---:|---:|---:|---:|
| KNN | 6 | %55,16 | %38,27 | 0,376 |
| Random Forest | 6 | %55,99 | %36,98 | 0,368 |
| XGBoost | 6 | %55,64 | %36,76 | 0,366 |
| ID3 | 6 | %55,22 | %36,05 | 0,358 |
| Gini | 6 | %55,57 | %35,56 | 0,339 |
| Logistic Regression | 6 | %55,42 | %35,34 | 0,337 |
| Twoing | 6 | %54,62 | %34,86 | 0,331 |
| C4.5 | 6 | %55,20 | %35,17 | 0,323 |

## Nihai test

| Varlık | Model | Test gözlemi | Doğruluk | Dengeli doğruluk | Makro F1 | En güçlü baseline Makro F1 |
|---|---|---:|---:|---:|---:|---:|
| Altın | Gini | 989 | %53,08 | %35,56 | 0,354 | 0,323 |
| Gümüş | KNN | 989 | %51,77 | %51,51 | 0,343 | 0,320 |
| Brent | XGBoost | 723 | %50,62 | %33,74 | 0,339 | 0,320 |
| WTI | KNN | 990 | %50,71 | %33,72 | 0,336 | 0,327 |
| USD/TRY | ID3 | 828 | %78,38 | %36,16 | 0,359 | 0,387 |
| EUR/TRY | Random Forest | 828 | %54,47 | %34,19 | 0,318 | 0,339 |

Dört model Makro F1'de en güçlü baseline'ı geçti. USD/TRY ve EUR/TRY için Persistence baseline'ı daha yüksek Makro F1 verdi. USD/TRY'nin %78,38 doğruluğuna %36,16 dengeli doğruluk eşlik ediyor. Sınıflar arası performansı değerlendirmek için iki metriği ve Makro F1'i birlikte okumak gerekir.

Tabloların yerel kaynakları `reports/model_comparison/algorithm_summary.csv` ve `reports/final_test/final_test_results.csv`. Sonuçlar okunabilirlik için yuvarlandı.

## Kümeleme deneyleri

| Deney | Altın, gümüş, Brent, WTI | USD/TRY, EUR/TRY |
|---|---:|---:|
| K-Means merkezleri ve profilleri | Sabit K=3 | Sabit K=3 |
| Seçilen K ile algoritma karşılaştırması | K=2 | K=3 |

Dört bilimsel uyarı, ilk gruptaki dört varlıkta bu iki deneyin K değerlerinin farklı olduğunu bildirir. Merkezler standardizasyonun tersi uygulanarak özellik ölçeğine dönüştürülür. Getiriler ve SMA'ya uzaklıklar yüzde, volatilite ise yüzde cinsinden tek gözlem getirilerinin 20 gözlemlik standart sapmasıdır. RSI 0–100 puan, Bollinger konumu birimsizdir ve bantların dışındaki fiyatlarda 0–1 aralığını aşabilir.

Single Linkage en büyük kümeye gözlemlerin yaklaşık %99,95–%99,98'ini topladı. Yüksek Silhouette değerleri bu dengesiz küme yapısıyla birlikte değerlendirilmelidir. Kaynak raporlar `kmeans_summary.csv`, `kmeans_centroids.csv`, `optimal_k_summary.csv` ve `algorithm_comparison.csv`.

## Finans terminali

Sekiz sayfa tarihsel fiyat grafikleri, varlık analizi, ekonomik göstergeler, GPR, Apriori, kümeleme, model laboratuvarı ve tahmin kartlarını bir araya getirir. Gerçek OHLC ve hacim olan serilerde mum ve hacim panelleri bulunur. Teknik göstergeler SMA 20/50/200, Bollinger bantları, MACD ve RSI'dır. Terminal canlı finansal veri çekmez.

### Ekran görüntüleri

| Apriori Analizi | Model Laboratuvarı |
| :--- | :--- |
| [![Apriori kurallarının özeti ve birliktelik ağı](screenshots/apriori-analysis.png)](screenshots/apriori-analysis.png) | [![Sekiz algoritmanın dengeli doğruluk karşılaştırması](screenshots/model-laboratory.png)](screenshots/model-laboratory.png) |
| Birliktelik ağı, güçlü ve doğrulanmış kural sayıları. | Altı varlık için doğrulama deneyleri ve dengeli doğruluk matrisi. |

## Google Colab'da çalıştırma

1. [Çıktıları temizlenmiş notebook'u](ml/notebooks/BorsaIQ_GitHub.ipynb) Google Colab'a yükleyin. CPU çalışma zamanı yeterlidir.
2. Google Drive'da `MyDrive/BorsaIQ/data/raw/` altında erişim izniniz olan özgün dosyaları bulundurun. Notebook'un beklediği dosya adları Drive bağlama ve veri okuma hücrelerinde yazılıdır. Mevcut çalışmayı tekrar açmak için izinli özel kopyanızdaki `data/processed/`, `reports/` ve `models/final/` dizinlerini aynı proje köküne yerleştirin.
3. [Colab bağımlılık listesini](requirements-colab.txt) kontrol edin. Notebook'un erken ortam denetimi Python 3.13 ve belirli paket sürümlerini bekler. Liste, ölçülen sürümleri ve sürümü sabitlenmemiş diğer bağımlılıkları içerir.
4. Eğitimleri yeniden üretmek için hücreleri notebook sırasıyla çalıştırın. Yalnızca mevcut sonuçları incelemek istiyorsanız Drive'ı bağladıktan sonra saklanan özel artefaktları kullanın, HTML terminaline ait hücreler ve rapor bağlantılarıyla ilerleyin. Ayrı sekme için notebook'un mevcut Colab sunucu başlatıcısını kullanın. Önceki Gradio denemesinde `share=True` var. Özel verilerle bu prototip hücresini atlayın.
5. Kaydedilmiş modelleri yalnızca kendi güvenilir dışa aktarımınızdan yükleyin. Temiz notebook eğitim verileri, model dosyaları ve kaydedilmiş sonuçlar olmadan tüm akışı yeniden üretemez.

## Testler ve sınırlamalar

- Colab nihai sistem kontrol çıktısında **103 başarılı, 0 başarısız kontrol ve 4 bilimsel uyarı** kayıtlıdır. Bu sayı yazılım ve veri kontrollerini özetler. Sınıflandırma başarısı ayrı test tablosunda yer alır.
- Makroekonomik serilerin gerçek yayımlanma tarihleri ve geçmiş revizyonları tam doğrulanmadı. Ekonomik ve jeopolitik ilişkiler gözlemseldir ve nedensellik kanıtı sunmaz.
- Ölçülen sonuçlar tarihsel ayrımlara, veri kapsamına ve sınıf dağılımına bağlıdır. Model olasılıkları kalibre edilmiş güven olarak yorumlanmamalıdır.
- Proje akademik araştırma amaçlıdır ve yatırım tavsiyesi sunmaz.

## Gelecek çalışmalar

Gerçek yayın takvimleri ve revizyon serileriyle zaman uyumunu denetlemek, farklı dönemlerde ileri yürüyen değerlendirme yapmak, veri hakları doğrulanan demo çıktıları hazırlamak ve ayrık web bileşenlerinin uçtan uca entegrasyonunu tamamlamak.
