<img src="screenshots/borsaiq-banner.png" alt="BorsaIQ proje bannerı" width="100%">

[English](README.md) | **[Türkçe](README.tr.md)**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=black) ![scikit-learn](https://img.shields.io/badge/scikit--learn-E66D16?style=flat-square&logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-2B6A4A?style=flat-square) ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=flat-square&logo=html5&logoColor=white) ![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=flat-square&logo=css&logoColor=white) ![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black)

# BorsaIQ

BorsaIQ, altı finansal varlık üzerinde veri madenciliği ve makine öğrenmesi deneylerini etkileşimli bir finans terminaline taşıyan akademik bir yazılım projesidir. Tarihsel fiyat davranışlarını, makroekonomik ilişkileri ve ayrılmış test sonuçlarını tek bir arayüzde inceleyebilirsiniz.

## Genel Bakış

<img src="screenshots/documentation/market-overview.png" alt="BorsaIQ Genel Bakış ekranında mum grafiği ve takip listesi" width="100%">

*Banner grafikleri temsilidir. Terminal önizlemesinde paylaşım izni doğrulanmamış fiyat ve hacim alanları maskelendi.*

## Araştırma Özeti

| Ölçüm | Sonuç |
| :--- | ---: |
| Tarihsel fiyat gözlemi | 35.667 |
| Finansal varlık | 6 |
| Sınıflandırma algoritması | 8 |
| Model karşılaştırması | 48 |
| Nihai model | 6 |
| Ayrılmış nihai test gözlemi | 5.347 |
| Finans terminali sayfası | 8 |
| Başarılı sistem kontrolü | 103 |

## Araştırma Tasarımı

Çalışma altın, gümüş, Brent, WTI, USD/TRY ve EUR/TRY’yi kapsar. Son fiyat gözlemi **11 Aralık 2026** tarihindedir. Modeller bir sonraki mevcut fiyat gözleminin yönünü yükseliş, sabit veya düşüş olarak sınıflandırır. Eğitim, doğrulama ve nihai test kronolojik olarak ayrılır.

| Kaynak | Kullanım |
| :--- | :--- |
| Aethereal Commodity Prices | Tarihsel değerli metal ve petrol vadeli işlem fiyatları |
| TCMB EVDS | USD/TRY ve EUR/TRY döviz alış kurları |
| FRED | CPIAUCSL, FEDFUNDS ve DTWEXBGS |
| Caldara–Iacoviello GPR | Günlük ve aylık jeopolitik risk ölçümleri |
| Kaggle tarihsel kur arşivi | Yardımcı kur karşılaştırması |

## Veri Madenciliği Yöntemi

- **Veri hazırlama:** tarih ve değer kontrolleri, farklı frekansları zaman açısından eşleme ve varlık bazlı özellik üretimi.
- **Keşifsel analiz:** Pearson ve Spearman korelasyonları, FED faiz rejimleri, günlük ve aylık GPR karşılaştırmaları.
- **Örüntü analizi:** Apriori ile destek, güven ve lift; K-Means ve Single Linkage ile küme değerlendirmesi.
- **Sınıflandırma:** altı varlık üzerinde sekiz algoritmanın karşılaştırılması. Regresyon deneyleri ayrı yürütüldü.

## Model Karşılaştırması

Altı varlıktaki doğrulama ortalamaları, Makro F1’e göre sıralandı.

| Algoritma | Deney | Doğruluk | Dengeli doğruluk | Makro F1 |
| :--- | ---: | ---: | ---: | ---: |
| KNN | 6 | %55,16 | %38,27 | 0,376 |
| Random Forest | 6 | %55,99 | %36,98 | 0,368 |
| XGBoost | 6 | %55,64 | %36,76 | 0,366 |
| ID3 | 6 | %55,22 | %36,05 | 0,358 |
| Gini | 6 | %55,57 | %35,56 | 0,339 |
| Logistic Regression | 6 | %55,42 | %35,34 | 0,337 |
| Twoing | 6 | %54,62 | %34,86 | 0,331 |
| C4.5 | 6 | %55,20 | %35,17 | 0,323 |

## Nihai Test Sonuçları

| Varlık | Model | Test gözlemi | Doğruluk | Dengeli doğruluk | Makro F1 | En güçlü baseline Makro F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Altın | Gini | 989 | %53,08 | %35,56 | 0,354 | 0,323 |
| Gümüş | KNN | 989 | %51,77 | %51,51 | 0,343 | 0,320 |
| Brent | XGBoost | 723 | %50,62 | %33,74 | 0,339 | 0,320 |
| WTI | KNN | 990 | %50,71 | %33,72 | 0,336 | 0,327 |
| USD/TRY | ID3 | 828 | %78,38 | %36,16 | 0,359 | 0,387 |
| EUR/TRY | Random Forest | 828 | %54,47 | %34,19 | 0,318 | 0,339 |

Dört model Makro F1’de en güçlü baseline’ı geçti. USD/TRY ve EUR/TRY için Persistence daha yüksek Makro F1 verdi. USD/TRY’de %78,38 doğruluk ve %36,16 dengeli doğruluk birlikte değerlendirilmeli.

Kaynak raporlar `algorithm_summary.csv` ve `final_test_results.csv`. Değerler gösterim için yuvarlandı.

## Finans Terminali Özellikleri

- OHLC verisi bulunan serilerde mum grafikleri, hacim panelleri, SMA 20/50/200, Bollinger bantları, MACD ve RSI.
- Takip listesi, dönemsel getiriler, volatilite, zirveden düşüş ve normalize performans.
- Makroekonomi ve GPR matrisleri, Apriori ağı ve kümeleme grafikleri.
- Doğrulama karşılaştırması, ayrılmış test metrikleri ve altı varlığın kayıtlı tahmin kartları.

## Uygulama Ekranları

### Varlık Analizi

Gümüş getirileri, volatilite ve zirveden düşüş.

<img src="screenshots/documentation/silver-asset-analysis.png" alt="Varlık Analizi" width="100%">

### Ekonomik Analiz

Beş gösterge için Pearson ve Spearman matrisleri.

<img src="screenshots/documentation/economic-analysis.png" alt="Ekonomik Analiz" width="100%">

### Jeopolitik Risk

Aylık GPR göstergeleri ve varlık getirisi korelasyonları.

<img src="screenshots/documentation/geopolitical-risk.png" alt="Jeopolitik Risk" width="100%">

### Apriori Analizi

Kural sayıları ve öncülleri sonuçlara bağlayan ağ.

<img src="screenshots/apriori-analysis.png" alt="Apriori Analizi" width="100%">

### Kümeleme Analizi

K-Means ve Single Linkage skorları ile küme büyüklükleri.

<img src="screenshots/documentation/clustering-analysis.png" alt="Kümeleme Analizi" width="100%">

### Model Laboratuvarı

Sekiz algoritmanın doğrulama deneylerindeki dengeli doğruluğu.

<img src="screenshots/model-laboratory.png" alt="Model Laboratuvarı" width="100%">

### Yapay Zekâ Tahminleri

Sonraki gözlem için kaydedilmiş tahminler ve ayrı test metrikleri.

<img src="screenshots/documentation/ai-predictions.png" alt="Yapay Zekâ Tahminleri" width="100%">

### Görseller hakkında

Ekranlar tarihsel araştırma akışını gösterir. Paylaşım izni doğrulanmayan fiyat alanları maskelidir.

## Sistem Mimarisi

```mermaid
flowchart TD
    Sources --> Clean
    Clean --> Features
    Features --> EDA
    Features --> Mining
    Features --> Train
    Train --> Eval
    EDA --> Terminal
    Mining --> Terminal
    Eval --> Terminal
    Sources["Veri kaynakları"]
    Clean["Temizleme ve zaman uyumu"]
    Features["Özellik mühendisliği"]
    EDA["Keşifsel analiz"]
    Mining["Apriori ve kümeleme"]
    Train["Kronolojik ayrım ve model eğitimi"]
    Eval["Doğrulama ve nihai test"]
    Terminal["Finans terminali"]
```

## Teknoloji Yığını

| Katman | Teknolojiler |
| :--- | :--- |
| Araştırma ortamı | Python 3.13, Google Colab |
| Veri ve modelleme | pandas, NumPy, SciPy, scikit-learn, XGBoost |
| Analiz grafikleri ve serileştirme | Matplotlib, Seaborn, joblib, cloudpickle |
| Finans terminali | HTML5, CSS3, JavaScript, Canvas |

Spring Boot, FastAPI, React ve PostgreSQL, uçtan uca tamamlanmamış ayrı bir web entegrasyonuna aittir. Tamamlanan terminal Colab akışı üzerinden çalışır.

## Depo Yapısı

```text
BorsaIQ/
├── README.md
├── README.tr.md
├── requirements-colab.txt
├── ml/notebooks/         # Colab akışı ve çalışma sırası
│   └── BorsaIQ_GitHub.ipynb
├── research/             # veri hazırlama, analiz, eğitim ve değerlendirme
├── interface/            # terminal şablonu, stiller, betikler ve Colab bağlantıları
└── screenshots/
    ├── borsaiq-banner.png
    ├── apriori-analysis.png
    ├── model-laboratory.png
    └── documentation/  # altı düzenlenmiş ekran önizlemesi
```

### Araştırma kaynak kodu

Aşağıdaki hücre numaraları depodaki notebook’a aittir ve 1’den başlar. Python dosyalarında kaynak hücreler `# %% Cell N` ile işaretlidir. Çalıştırma için notebook kullanılır. Ayrılan kodlar Colab oturumundaki ortak değişkenleri ve Drive yollarını kullanır. Bazı aşamalar önceki hücrelerin ürettiği dosyaları okur.

| Notebook hücreleri | `research/` altındaki kaynak dosyalar |
| :--- | :--- |
| 2, 4, 6, 8, 10 | `gold_baseline_experiment.py` ile ilk altın deneyi ve model dışa aktarımı |
| 12–16, 18–22, 24–27 | `data_preparation.py`, `exploratory_analysis.py`, `feature_engineering.py` ile veri temizleme, keşifsel analiz, hedefler ve kronolojik ayrımlar |
| 29–32, 34–39 | `apriori.py`, `clustering.py` ile birliktelik kuralları, K-Means ve Single Linkage |
| 41–46 | Veri hazırlığı (41) ve karşılaştırma (46) için `decision_tree_workflow.py`. 42–45. hücreler için `decision_tree_id3.py`, `decision_tree_c45.py`, `decision_tree_gini.py` ve `decision_tree_twoing.py` |
| 48–53, 54–56 | KNN doğrulaması ve sayısal getiri modelleri için `knn.py`, `return_regression.py` |
| 58, 59, 60, 61–65, 66 | Eğitim, model karşılaştırması, ayrılmış test ve model dosyası işlemleri için `logistic_regression.py`, `random_forest.py`, `xgboost_classifier.py`, `model_evaluation.py`, `model_artifacts.py` |

### Finans terminali kaynak kodu

Terminal kaynakları 69–92. hücrelerden ayrıldı. Önceki Gradio prototipleri (67–68) notebook’ta duruyor. `interface/terminal_templates.py`, `terminal.html.in` HTML şablonunu, `terminal.css` temel stil dosyasını ve `terminal.js` tarayıcı kodunu okur. Yapay zekâ paneli ve premium güncellemesi kendi CSS ve JavaScript dosyalarına sahiptir. Şablondaki yer tutuculara veriler çalıştırma sırasında notebook’tan aktarılır. HTML şablonuna fiyat gözlemleri gömülmedi.

Python dosyaları veri paketini oluşturma (69), şablon yükleme (70–71), fiyat, rapor ve tahmin girdileri (73–77), yapay zekâ paneli (78), premium güncellemesi (82), rapor kontrolleri ve bağlantı güncellemeleri (84–85, 87–89) ile son kontrolleri (91–92) kapsar. Görüntüleme ve Colab sunucu hücreleri (72, 79–81, 83, 86, 90) bu aşamalar arasında notebook’taki yerlerinde çalışır. Akış önceki araştırma hücrelerinin durumuna veya ayrı olarak izinli veri, rapor ve modellere bağlıdır. Ayrılan dosyaların sözdizimi kontrol edildi. Bağımsız çalıştırma ve tarayıcıda uçtan uca davranış doğrulanmadı.

## Google Colab Kurulumu

1. [BorsaIQ_GitHub.ipynb](ml/notebooks/BorsaIQ_GitHub.ipynb) dosyasını Colab’da CPU çalışma zamanı ile açın.
2. [requirements-colab.txt](requirements-colab.txt) dosyasını kontrol edin. Notebook’un erken ortam denetimi Python 3.13 ve belirli paket sürümlerini bekler.
3. Erişim izniniz olan kaynak dosyaları `MyDrive/BorsaIQ/data/raw/` altında hazırlayın. Dosya adları okuma hücrelerinde yer alır. Kayıtlı sonuçları incelemek için izinli `data/processed/`, `reports/` ve `models/final/` kopyalarınızı kullanın.
4. Sonuçları terminal ve rapor bağlantı hücrelerinden inceleyin. Önceki Gradio prototipi `share=True` ile açılır. Özel veriyle çalışırken bu prototip hücresini atlayın. Tüm akış için kaynak girdiler ayrıca edinilmelidir.

## Test Durumu

Orijinal Colab çalıştırmasında **103 başarılı sistem kontrolü, 0 başarısız kontrol ve 4 bilimsel uyarı** kaydedildi. Kontroller araştırma akışını ve terminal verilerini kapsar. Modelin başarımı ayrılmış test tablosunda verilir.

## Sınırlamalar ve Gelecek Çalışmalar

- **Dört kümeleme uyarısı.** Profil deneyi tüm varlıklarda sabit K=3 ile yürütüldü. Algoritma karşılaştırmasında altın, gümüş, Brent ve WTI için K=2, USD/TRY ve EUR/TRY için K=3 kullanıldı. Uyarılar ilk gruptaki dört varlığın farklı K değerlerini bildirir.
- **Küme dengesi.** Single Linkage, gözlemlerin yaklaşık %99,95–%99,98’ini en büyük kümeye topladı. Silhouette skorları bu dengesizlikle birlikte okunmalı. K-Means profillerinde getiri ve SMA uzaklığı yüzde, volatilite 20 gözlemdeki yüzde getirilerin standart sapması, RSI puan ve Bollinger konumu birimsizdir.
- **Zamanlama ve yorum.** Makroekonomik serilerin gerçek yayın tarihleri ve geçmiş revizyonları tam doğrulanmadı. Ekonomik ve jeopolitik korelasyonlar gözlemseldir. Model olasılıklarının kalibrasyonu doğrulanmadı.
- **Veri hakları ve kapsam.** Ham ve işlenmiş veri, eğitilmiş modeller, ayrıntılı raporlar ve fiyat gömülü HTML yayın paketi dışında tutulur. KNN dosyaları eğitim örneklerini içerebilir. Terminal tarihsel veriyle çalışır ve proje yatırım tavsiyesi sunmaz.
- **Gelecek çalışmalar.** Yayın takvimleri ve veri revizyonlarını doğrulamak, ileri yürüyen değerlendirme yapmak, izinli demo kapsamını genişletmek ve ayrı web entegrasyonunu tamamlamak.

## Geliştirici

**Abdullah Demirel** · Computer Engineering · [GitHub](https://github.com/AbdullahDemirel)
