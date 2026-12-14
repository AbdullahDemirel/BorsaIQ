# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 73
# ============================================================
# BORSAIQ - HÜCRE 5
# Gerçek finansal veri entegrasyonu
# ============================================================

from time import perf_counter

biq_start = perf_counter()

assert "terminal_data" in globals(), (
    "Önceki terminal_data değişkeni bulunamadı."
)

biq_frames = []

for asset in BIQ_ASSETS:

    assert asset in terminal_data, (
        f"Eksik varlık: {asset}"
    )

    df = terminal_data[asset].copy()

    df["asset"] = asset

    if "close" not in df.columns:
        df["close"] = df["value"]

    for col in ["open", "high", "low", "volume"]:
        if col not in df.columns:
            df[col] = np.nan

    # TCMB verilerinde sahte OHLC ve hacim oluşturma
    if asset in ["usd_try", "eur_try"]:
        df[["open", "high", "low", "volume"]] = np.nan

    df = df[
        [
            "date",
            "asset",
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]
    ].copy()

    biq_frames.append(df)

biq_candidate = pd.concat(
    biq_frames,
    ignore_index=True
)

biq_candidate["date"] = pd.to_datetime(
    biq_candidate["date"],
    errors="raise"
)

biq_candidate = biq_candidate.sort_values(
    ["asset", "date"]
).reset_index(drop=True)

# ============================================================
# Veri doğrulama
# ============================================================

assert len(biq_candidate) == 35667

assert biq_candidate["asset"].nunique() == 6

assert not biq_candidate.duplicated(
    ["asset", "date"]
).any()

assert np.isfinite(
    biq_candidate["close"]
).all()

# Doğrulanan veriyi terminale bağla
BIQ_PRICE_DATA = biq_candidate

# Finansal varlıkların gerçek veri kontrolleri
biq_checks = []

for asset in BIQ_ASSETS:

    df = biq_get_price_data(asset)

    biq_checks.append({
        "Varlık": BIQ_ASSETS[asset]["name"],
        "Kayıt": len(df),
        "OHLC": int(
            df[["open", "high", "low", "close"]]
            .notna().all(axis=1).sum()
        ),
        "Hacim": int(df["volume"].notna().sum()),
        "Son tarih": df["date"].max().date(),
        "Son fiyat": df["close"].iloc[-1]
    })

biq_check_df = pd.DataFrame(biq_checks)

assert biq_check_df["Kayıt"].sum() == 35667

print("=" * 65)
print("BORSAIQ - GERÇEK VERİ ENTEGRASYONU")
print("=" * 65)

display(biq_check_df)

print(f"Toplam kayıt: {len(BIQ_PRICE_DATA):,}")
print(f"Toplam varlık: {BIQ_PRICE_DATA['asset'].nunique()}")
print("Tekrarlanan kayıt: 0")
print("Yeni model eğitimi: Hayır")
print("Sahte finansal veri: Hayır")

print(
    f"Entegrasyon süresi: "
    f"{perf_counter() - biq_start:.2f} saniye"
)

print("\nFinans terminali başlatılıyor...")

biq_launch_terminal()

# %% Cell 74
# ============================================================
# BORSAIQ - HÜCRE 6
# Model performans entegrasyonu
# ============================================================

from pathlib import Path
from time import perf_counter

biq_start = perf_counter()

BIQ_ROOT = Path("/content/drive/MyDrive/BorsaIQ")

biq_test_path = (
    BIQ_ROOT / "reports" / "final_test"
    / "final_test_results.csv"
)

biq_comparison_path = (
    BIQ_ROOT / "reports" / "model_comparison"
    / "all_model_results.csv"
)

assert biq_test_path.exists(), "Test raporu bulunamadı."
assert biq_comparison_path.exists(), "Model karşılaştırma raporu bulunamadı."

biq_test_results = pd.read_csv(biq_test_path)
biq_all_models = pd.read_csv(biq_comparison_path)

print("Nihai test raporu sütunları:")
print(biq_test_results.columns.tolist())

# Farklı sütun isimleriyle uyumluluk
def biq_find_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Beklenen sütun bulunamadı: {candidates}"
    )

biq_algorithm_col = biq_find_column(
    biq_test_results,
    ["algorithm", "model_name", "model"]
)

biq_accuracy_col = biq_find_column(
    biq_test_results,
    ["test_accuracy", "accuracy"]
)

biq_balanced_col = biq_find_column(
    biq_test_results,
    ["test_balanced_accuracy", "balanced_accuracy"]
)

biq_f1_col = biq_find_column(
    biq_test_results,
    ["test_macro_f1", "macro_f1"]
)

biq_size_col = biq_find_column(
    biq_test_results,
    ["test_size", "test_samples", "test_count", "n_test"]
)

# ============================================================
# Nihai modelleri bağlantı katmanına hazırla
# ============================================================

assert len(biq_test_results) == 6
assert not biq_test_results["asset"].duplicated().any()
assert set(biq_test_results["asset"]) == set(BIQ_ASSETS)
assert len(biq_all_models) == 48

biq_model_candidate = {}

for _, row in biq_test_results.iterrows():

    asset = row["asset"]

    metrics = [
        float(row[biq_accuracy_col]),
        float(row[biq_balanced_col]),
        float(row[biq_f1_col])
    ]

    assert all(
        np.isfinite(v) and 0 <= v <= 1
        for v in metrics
    ), f"Geçersiz model metriği: {asset}"

    biq_model_candidate[asset] = {
        "model_name": str(row[biq_algorithm_col]),
        "accuracy": metrics[0],
        "balanced_accuracy": metrics[1],
        "macro_f1": metrics[2],
        "test_size": int(row[biq_size_col]),
        "evaluated_at": "Tarihsel test"
    }

assert sum(
    m["test_size"]
    for m in biq_model_candidate.values()
) == 5347

# ============================================================
# Model laboratuvarı
# ============================================================

biq_lab_columns = [
    "asset",
    "algorithm",
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_macro_f1"
]

assert all(
    col in biq_all_models.columns
    for col in biq_lab_columns
), "Model karşılaştırma sütunları uyuşmuyor."

biq_lab = biq_all_models[
    biq_lab_columns
].copy()

biq_lab["asset"] = biq_lab["asset"].map(
    lambda a: BIQ_ASSETS[a]["name"]
)

biq_lab = biq_lab.sort_values(
    "validation_macro_f1",
    ascending=False
)

for col in [
    "validation_accuracy",
    "validation_balanced_accuracy"
]:
    biq_lab[col] = biq_lab[col].map(
        lambda v: f"%{v * 100:.2f}"
    )

biq_lab["validation_macro_f1"] = (
    biq_lab["validation_macro_f1"].round(4)
)

biq_lab.columns = [
    "Varlık",
    "Algoritma",
    "Validation Accuracy",
    "Validation Balanced Accuracy",
    "Validation Macro F1"
]

# Doğrulanan sonuçları terminale bağla

BIQ_MODEL_RESULTS = biq_model_candidate

BIQ_ANALYSIS["laboratory"] = {
    "columns": biq_lab.columns.tolist(),
    "rows": biq_lab.values.tolist()
}

# ============================================================
# Entegrasyon raporu
# ============================================================

biq_model_summary = pd.DataFrame([
    {
        "Varlık": BIQ_ASSETS[asset]["name"],
        "Model": model["model_name"],
        "Accuracy (%)": round(
            model["accuracy"] * 100, 2
        ),
        "Balanced Accuracy (%)": round(
            model["balanced_accuracy"] * 100, 2
        ),
        "Macro F1": round(model["macro_f1"], 4),
        "Test sayısı": model["test_size"]
    }
    for asset, model in BIQ_MODEL_RESULTS.items()
])

print("\n" + "=" * 65)
print("BORSAIQ - MODEL PERFORMANS ENTEGRASYONU")
print("=" * 65)

display(biq_model_summary)

print("Bağlanan nihai model:", len(BIQ_MODEL_RESULTS))
print("Karşılaştırılan model:", len(biq_lab))
print("Toplam test örneği:", 5347)
print("Yeni model eğitimi: Hayır")
print("Model parametre değişikliği: Hayır")
print("Gerçek tahmin entegrasyonu: Henüz yapılmadı")

print(
    f"Entegrasyon süresi: "
    f"{perf_counter() - biq_start:.2f} saniye"
)

print("\nFinans terminali güncelleniyor...")

biq_launch_terminal()

# %% Cell 75
# ============================================================
# BORSAIQ - HÜCRE 7
# Veri Madenciliği Analizlerinin Terminale Entegrasyonu
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np

BIQ_ROOT = Path("/content/drive/MyDrive/BorsaIQ")
BIQ_REPORTS = BIQ_ROOT / "reports"

assert BIQ_REPORTS.exists(), "Rapor klasörü bulunamadı."
assert isinstance(BIQ_ANALYSIS, dict)
assert callable(biq_launch_terminal)

# ------------------------------------------------------------
# 1. Mevcut raporları keşfet
# ------------------------------------------------------------

biq_report_files = sorted(BIQ_REPORTS.rglob("*.csv"))

print(f"Bulunan CSV raporu: {len(biq_report_files)}")

def biq_find_reports(keywords):
    return [
        path for path in biq_report_files
        if any(
            keyword.lower() in
            str(path.relative_to(BIQ_REPORTS)).lower()
            for keyword in keywords
        )
    ]

# ------------------------------------------------------------
# 2. Raporları arayüz formatına dönüştür
# ------------------------------------------------------------

def biq_report_to_table(path, max_rows=150):

    df = pd.read_csv(path)

    df = df.replace([np.inf, -np.inf], np.nan)

    numeric_cols = df.select_dtypes(
        include="number"
    ).columns

    df[numeric_cols] = df[numeric_cols].round(4)

    df = df.head(max_rows)

    df = df.astype(object).where(
        pd.notna(df), None
    )

    return {
        "columns": [str(col) for col in df.columns],
        "rows": df.values.tolist()
    }


def biq_combine_reports(paths, max_rows=150):

    frames = []

    for path in paths:

        try:
            df = pd.read_csv(path)

            if df.empty:
                continue

            df = df.head(max_rows).copy()

            df.insert(
                0,
                "Rapor",
                path.stem
            )

            frames.append(df)

            print(f"  [OK] {path.name}")

        except Exception as exc:
            print(f"  [HATA] {path.name}: {exc}")

    if not frames:
        return {
            "columns": [],
            "rows": []
        }

    combined = pd.concat(
        frames,
        ignore_index=True,
        sort=False
    )

    combined = combined.replace(
        [np.inf, -np.inf],
        np.nan
    )

    numeric_cols = combined.select_dtypes(
        include="number"
    ).columns

    combined[numeric_cols] = (
        combined[numeric_cols].round(4)
    )

    combined = combined.astype(object).where(
        pd.notna(combined), None
    )

    return {
        "columns": [
            str(col) for col in combined.columns
        ],
        "rows": combined.values.tolist()
    }


# ------------------------------------------------------------
# 3. Ekonomik analiz
# ------------------------------------------------------------

print("\n[1/5] Ekonomik Analiz")

biq_economy_paths = [
    BIQ_REPORTS / "eda/economic_correlation.csv",
    BIQ_REPORTS / "eda/fed_regime_analysis.csv"
]

biq_economy_paths = [
    path for path in biq_economy_paths
    if path.exists()
]

BIQ_ANALYSIS["economy"] = biq_combine_reports(
    biq_economy_paths
)

# ------------------------------------------------------------
# 4. Jeopolitik risk analizi
# ------------------------------------------------------------

print("\n[2/5] Jeopolitik Risk Analizi")

biq_geopolitics_paths = [
    BIQ_REPORTS / "eda/gpr_correlation.csv",
    BIQ_REPORTS / "eda/gpr_risk_analysis.csv"
]

biq_geopolitics_paths = [
    path for path in biq_geopolitics_paths
    if path.exists()
]

BIQ_ANALYSIS["geopolitics"] = biq_combine_reports(
    biq_geopolitics_paths
)

# ------------------------------------------------------------
# 5. Apriori birliktelik kuralları
# ------------------------------------------------------------

print("\n[3/5] Apriori Analizi")

biq_apriori_paths = biq_find_reports([
    "apriori",
    "association_rules",
    "frequent_itemsets"
])

# Ham işlem verileri yerine analiz raporlarını kullan

biq_apriori_paths = [
    path for path in biq_apriori_paths
    if not any(
        word in path.stem.lower()
        for word in [
            "transaction",
            "encoded",
            "onehot",
            "one_hot"
        ]
    )
]

BIQ_ANALYSIS["apriori"] = biq_combine_reports(
    biq_apriori_paths
)

# ------------------------------------------------------------
# 6. K-Means ve Single Linkage
# ------------------------------------------------------------

print("\n[4/5] Kümeleme Analizi")

biq_clustering_paths = biq_find_reports([
    "clustering",
    "kmeans",
    "k_means",
    "single_linkage",
    "hierarchical"
])

# Tekil gözlem atamaları yerine özet raporları kullan

biq_clustering_paths = [
    path for path in biq_clustering_paths
    if not any(
        word in path.stem.lower()
        for word in [
            "assignments",
            "predictions",
            "clustered_data",
            "distance_matrix"
        ]
    )
]

BIQ_ANALYSIS["clustering"] = biq_combine_reports(
    biq_clustering_paths
)

# ------------------------------------------------------------
# 7. Model laboratuvarı
# ------------------------------------------------------------

print("\n[5/5] Model Laboratuvarı")

biq_laboratory_path = (
    BIQ_REPORTS /
    "model_comparison/all_model_results.csv"
)

if biq_laboratory_path.exists():

    BIQ_ANALYSIS["laboratory"] = (
        biq_report_to_table(
            biq_laboratory_path,
            max_rows=100
        )
    )

    print(f"  [OK] {biq_laboratory_path.name}")

else:
    BIQ_ANALYSIS["laboratory"] = {
        "columns": [],
        "rows": []
    }

    print("  [UYARI] Model karşılaştırma raporu bulunamadı.")

# ------------------------------------------------------------
# 8. Entegrasyon kontrolleri
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("BORSAIQ - ANALİZ ENTEGRASYON RAPORU")
print("=" * 65)

biq_section_names = {
    "economy": "Ekonomik Analiz",
    "geopolitics": "Jeopolitik Risk",
    "apriori": "Apriori",
    "clustering": "Kümeleme",
    "laboratory": "Model Laboratuvarı"
}

biq_connected_sections = 0
biq_total_analysis_rows = 0

for section, name in biq_section_names.items():

    data = BIQ_ANALYSIS[section]

    row_count = len(data["rows"])
    col_count = len(data["columns"])

    valid = (
        row_count > 0
        and col_count > 0
        and all(
            len(row) == col_count
            for row in data["rows"]
        )
    )

    if valid:
        biq_connected_sections += 1
        biq_total_analysis_rows += row_count

    status = "BAŞARILI" if valid else "KONTROL GEREKLİ"

    print(
        f"{name:22s} | "
        f"{row_count:5d} satır | "
        f"{col_count:3d} sütun | "
        f"{status}"
    )

print("-" * 65)
print(f"Bağlanan modül: {biq_connected_sections}/5")
print(f"Toplam analiz satırı: {biq_total_analysis_rows}")
print("Yeni model eğitimi: Hayır")
print("Mevcut raporlar değiştirildi: Hayır")
print("Gerçek fiyat verileri değiştirildi: Hayır")

# ------------------------------------------------------------
# 9. Güncellenmiş terminali aç
# ------------------------------------------------------------

if biq_connected_sections == 5:
    print("\nTüm analiz modüllerine veri bağlandı.")
else:
    print("\nEksik modüller ayrıca kontrol edilecek.")

biq_launch_terminal(height=1150)

# %% Cell 76
# ============================================================
# BORSAIQ - HÜCRE 8.1
# Nihai model çıkarım altyapısının doğrulanması
# ============================================================

import inspect
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 65)
print("BORSAIQ - YAPAY ZEKA ENTEGRASYONU")
print("=" * 65)

# ------------------------------------------------------------
# 1. Mevcut çıkarım fonksiyonlarını kontrol et
# ------------------------------------------------------------

biq_required_functions = [
    "final_prepare_asset",
    "final_encode_labels",
    "final_predict"
]

print("\n[1/5] Model çıkarım fonksiyonları")

for name in biq_required_functions:

    obj = globals().get(name)

    if callable(obj):
        print(f"[OK] {name}{inspect.signature(obj)}")
    else:
        print(f"[EKSIK] {name}")

# ------------------------------------------------------------
# 2. Eğitilmiş model nesnelerini kontrol et
# ------------------------------------------------------------

print("\n[2/5] Mevcut model koleksiyonları")

biq_model_objects = {}

for name, obj in list(globals().items()):

    if name.startswith("_") or name.startswith("biq_"):
        continue

    if not isinstance(obj, dict):
        continue

    if not any(
        word in name.lower()
        for word in ["model", "scaler", "adapter"]
    ):
        continue

    asset_keys = [
        key for key in obj
        if isinstance(key, str) and key in BIQ_ASSETS
    ]

    if asset_keys:

        biq_model_objects[name] = obj

        print(f"\n{name}:")

        for asset in asset_keys:

            model = obj[asset]

            print(
                f"  {asset:10s} | "
                f"{type(model).__name__:25s} | "
                f"predict: {hasattr(model, 'predict')} | "
                f"predict_proba: "
                f"{hasattr(model, 'predict_proba')}"
            )

            if isinstance(model, dict):
                print("    Anahtarlar:", list(model.keys()))

# ------------------------------------------------------------
# 3. Son tarihli özellik verilerini kontrol et
# ------------------------------------------------------------

print("\n[3/5] Güncel özellik verileri")

biq_features_path = Path(
    "/content/drive/MyDrive/BorsaIQ/"
    "data/processed/borsaiq_features.csv"
)

assert biq_features_path.exists(), (
    "Özellik veri dosyası bulunamadı."
)

biq_inference_data = pd.read_csv(
    biq_features_path,
    parse_dates=["date"]
)

biq_inference_features = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

assert all(
    col in biq_inference_data.columns
    for col in biq_inference_features
), "Model özellikleri uyuşmuyor."

biq_latest_rows = {}

biq_inference_checks = []

for asset in BIQ_ASSETS:

    df = biq_inference_data.loc[
        biq_inference_data["asset"] == asset
    ].sort_values("date").copy()

    assert not df.empty, f"Veri bulunamadı: {asset}"

    latest = df.tail(1).copy()

    X = latest[biq_inference_features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    valid = bool(
        np.isfinite(X.to_numpy(dtype=float)).all()
    )

    biq_latest_rows[asset] = latest

    biq_inference_checks.append({
        "Varlık": BIQ_ASSETS[asset]["name"],
        "Model": BIQ_MODEL_RESULTS[asset]["model_name"],
        "Son tarih": latest["date"].iloc[0],
        "Özellik sayısı": len(biq_inference_features),
        "Geçerli özellikler": valid
    })

display(pd.DataFrame(biq_inference_checks))

# ------------------------------------------------------------
# 4. Mevcut çıkarım fonksiyonunun yapısını göster
# ------------------------------------------------------------

print("\n[4/5] Nihai çıkarım fonksiyonu")

if callable(globals().get("final_predict")):

    try:
        print(inspect.getsource(final_predict))

    except (OSError, TypeError):
        print("Fonksiyon kaynak kodu okunamadı.")

# ------------------------------------------------------------
# 5. Sonuç
# ------------------------------------------------------------

print("\n[5/5] Entegrasyon hazırlık raporu")

print("-" * 65)

print(
    "Bulunan model koleksiyonu:",
    len(biq_model_objects)
)

print(
    "Hazırlanan varlık:",
    len(biq_latest_rows)
)

print(
    "Geçerli son gözlem:",
    sum(
        row["Geçerli özellikler"]
        for row in biq_inference_checks
    ),
    "/ 6"
)

print("Yeni model eğitimi: Hayır")
print("Model parametre değişikliği: Hayır")
print("Sahte tahmin üretildi: Hayır")
print("Arayüz değiştirildi: Hayır")

print("=" * 65)
print("MODEL ENTEGRASYON KONTROLU TAMAMLANDI")
print("=" * 65)

# %% Cell 77
# ============================================================
# BORSAIQ - HÜCRE 8.2
# Altı nihai model ile gerçek yön tahmini
# ============================================================

from time import perf_counter

biq_start = perf_counter()

BIQ_DIRECTION_LABELS = {
    -1: "Düşüş",
     0: "Sabit",
     1: "Yükseliş"
}

assert list(FINAL_FEATURES) == biq_inference_features

assert set(final_selected_models) == set(BIQ_ASSETS)

biq_prediction_candidate = {}
biq_prediction_report = []

# ------------------------------------------------------------
# 1. Altı nihai model ile tahmin üret
# ------------------------------------------------------------

for asset in BIQ_ASSETS:

    model = final_selected_models[asset]

    algorithm = BIQ_MODEL_RESULTS[asset]["model_name"]

    input_mode = final_model_input_modes[asset]

    latest = biq_latest_rows[asset].copy()

    X = latest[FINAL_FEATURES].to_numpy(dtype=float)

    assert X.shape == (1, len(FINAL_FEATURES))
    assert np.isfinite(X).all()

    # Daha önce doğrulanmış nihai çıkarım fonksiyonu

    prediction = final_predict(
        model=model,
        algorithm=algorithm,
        asset=asset,
        X=X,
        input_mode=input_mode
    )

    direction = int(prediction[0])

    assert direction in [-1, 0, 1]

    # Olasılık desteği olmayan modeller için None

    probabilities = {
        -1: None,
         0: None,
         1: None
    }

    probability_available = False

    # --------------------------------------------------------
    # 2. Gerçek model olasılıklarını hesapla
    # --------------------------------------------------------

    if callable(getattr(model, "predict_proba", None)):

        if algorithm == "KNN":

            X_input = knn_scalers[asset].transform(X)

        elif input_mode == "dataframe":

            X_input = pd.DataFrame(
                X,
                columns=FINAL_FEATURES
            )

        else:

            X_input = X

        raw_probs = np.asarray(
            model.predict_proba(X_input),
            dtype=float
        )

        classes = np.asarray(model.classes_)

        assert raw_probs.shape == (1, len(classes))

        raw_probs = raw_probs[0]

        assert np.isfinite(raw_probs).all()

        assert (
            (raw_probs >= 0) &
            (raw_probs <= 1)
        ).all()

        assert np.isclose(
            raw_probs.sum(),
            1.0,
            atol=1e-6
        )

        # XGBoost: 0, 1, 2 -> -1, 0, 1

        if algorithm == "XGBoost":

            assert np.isin(classes, [0, 1, 2]).all()

            classes = classes.astype(int) - 1

        else:

            classes = final_encode_labels(classes)

        assert np.isin(classes, [-1, 0, 1]).all()
        assert len(set(classes)) == len(classes)

        # Modelde bulunmayan sınıf için sıfır olasılık

        probabilities = {
            -1: 0.0,
             0: 0.0,
             1: 0.0
        }

        for cls, prob in zip(classes, raw_probs):

            probabilities[int(cls)] = float(prob)

        assert np.isclose(
            sum(probabilities.values()),
            1.0,
            atol=1e-6
        )

        assert np.isclose(
            probabilities[direction],
            max(probabilities.values()),
            atol=1e-6
        ), f"Tahmin ve olasılık uyuşmazlığı: {asset}"

        probability_available = True

    # --------------------------------------------------------
    # 3. Terminal için tahmin kaydı
    # --------------------------------------------------------

    as_of = latest["date"].iloc[0].strftime("%Y-%m-%d")

    biq_prediction_candidate[asset] = {
        "label": BIQ_DIRECTION_LABELS[direction],
        "probability_up": probabilities[1],
        "probability_flat": probabilities[0],
        "probability_down": probabilities[-1],
        "as_of": as_of,
        "horizon": "Sonraki fiyat gözlemi",
        "model_name": algorithm,
        "probability_available": probability_available
    }

    biq_prediction_report.append({
        "Varlık": BIQ_ASSETS[asset]["name"],
        "Model": algorithm,
        "Veri tarihi": as_of,
        "Tahmin": BIQ_DIRECTION_LABELS[direction],
        "Yükseliş (%)": (
            round(probabilities[1] * 100, 2)
            if probability_available else "—"
        ),
        "Sabit (%)": (
            round(probabilities[0] * 100, 2)
            if probability_available else "—"
        ),
        "Düşüş (%)": (
            round(probabilities[-1] * 100, 2)
            if probability_available else "—"
        ),
        "Olasılık desteği": probability_available
    })

# ------------------------------------------------------------
# 4. Nihai doğrulama
# ------------------------------------------------------------

assert len(biq_prediction_candidate) == 6

assert sum(
    p["probability_available"]
    for p in biq_prediction_candidate.values()
) == 4

BIQ_PREDICTIONS = biq_prediction_candidate

biq_prediction_df = pd.DataFrame(
    biq_prediction_report
)

# ------------------------------------------------------------
# 5. Tahmin raporu
# ------------------------------------------------------------

print("=" * 70)
print("BORSAIQ - GERCEK YAPAY ZEKA TAHMINLERI")
print("=" * 70)

display(biq_prediction_df)

print("-" * 70)

print("Başarılı yön tahmini: 6/6")
print("Olasılık üreten model: 4/6")
print("Yalnızca yön tahmini üreten model: 2/6")
print("Tahmin sınıfları: Düşüş / Sabit / Yükseliş")
print("Tahmin ufku: Sonraki fiyat gözlemi")
print("Yeni model eğitimi: Hayır")
print("Model parametre değişikliği: Hayır")
print("Sahte olasılık üretildi: Hayır")

print(
    f"İşlem süresi: "
    f"{perf_counter() - biq_start:.2f} saniye"
)

print("-" * 70)
print("Tahminler BIQ_PREDICTIONS değişkenine aktarıldı.")
print("Üç sınıflı arayüz güncellemesi bekleniyor.")
print("=" * 70)
