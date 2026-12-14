# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 66
# ============================================================
# BORSAIQ - ASAMA 8.6
# MODEL KAYDETME VE YENIDEN YUKLEME
# ============================================================

import os
import json
import shutil
import hashlib
import inspect
import platform
import time
import warnings
import cloudpickle
import joblib
import sklearn
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("default")

start_time = time.time()

print("=" * 70)
print("BORSAIQ - ASAMA 8.6")
print("MODEL KAYDETME VE YENIDEN YUKLEME")
print("=" * 70)

# ============================================================
# 1. KLASORLER VE SABIT MODEL SECIMLERI
# ============================================================

ROOT = Path("/content/drive/MyDrive/BorsaIQ")

MODEL_DIR = ROOT / "models" / "final"
REPORT_DIR = ROOT / "reports" / "final_test"
SAVE_REPORT_DIR = ROOT / "reports" / "model_export"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
SAVE_REPORT_DIR.mkdir(parents=True, exist_ok=True)

EXPORT_MODELS = {
    "brent": "XGBoost",
    "eur_try": "Random Forest",
    "gold": "Gini",
    "silver": "KNN",
    "usd_try": "ID3",
    "wti": "KNN"
}

EXPORT_NAMES = {
    "brent": "Brent Petrol",
    "eur_try": "Euro/TL",
    "gold": "Altin",
    "silver": "Gumus",
    "usd_try": "Dolar/TL",
    "wti": "WTI Petrol"
}

EXPORT_FEATURES = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

EXPORT_TARGET = "target_direction_1"

CLASS_NAMES = {
    -1: "Dusus",
    0: "Sabit",
    1: "Yukselis"
}

print("\nModel klasoru:", MODEL_DIR)

# ============================================================
# 2. ONCEKI ASAMA RAPORLARINI KONTROL ET
# ============================================================

required_reports = [
    "final_test_results.csv",
    "final_test_predictions.csv",
    "final_test_classification_report.csv",
    "final_test_baselines.csv",
    "final_test_data_periods.csv",
    "final_test_validation_checks.csv",
    "final_test_summary.csv"
]

for filename in required_reports:

    path = REPORT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Asama 8.5 raporu bulunamadi: {filename}"
        )

    print("Rapor kontrolu: BASARILI -", filename)

export_test_results = pd.read_csv(
    REPORT_DIR / "final_test_results.csv"
)

export_test_predictions = pd.read_csv(
    REPORT_DIR / "final_test_predictions.csv"
)

export_test_baselines = pd.read_csv(
    REPORT_DIR / "final_test_baselines.csv"
)

export_periods = pd.read_csv(
    REPORT_DIR / "final_test_data_periods.csv"
)

assert len(export_test_results) == 6
assert len(export_test_predictions) == 5347

for asset, algorithm in EXPORT_MODELS.items():

    row = export_test_results.loc[
        export_test_results["asset"] == asset
    ]

    assert len(row) == 1
    assert row.iloc[0]["algorithm"] == algorithm

print("\nModel secimleri: BASARILI")
print("Test kaydi:", len(export_test_predictions))

# ============================================================
# 3. EGITILMIS MODELLERI BELLEKTEN AL
# ============================================================

def export_get_model(asset, algorithm):

    registry_names = {
        "XGBoost": "xgb_models",
        "Random Forest": "rf_models",
        "Gini": "gini_models",
        "KNN": "knn_models",
        "ID3": "id3_models"
    }

    registry_name = registry_names[algorithm]

    if registry_name not in globals():
        raise RuntimeError(
            f"Model sozlugu bulunamadi: {registry_name}"
        )

    registry = globals()[registry_name]

    if asset not in registry:
        raise RuntimeError(
            f"Model bulunamadi: {registry_name}/{asset}"
        )

    entry = registry[asset]

    if isinstance(entry, dict):

        for key in [
            "model",
            "estimator",
            "classifier",
            "tree"
        ]:

            if key in entry:
                return entry[key], entry

        raise RuntimeError(
            f"Model nesnesi belirlenemedi: {asset}"
        )

    return entry, {}


def export_get_scaler(asset, algorithm, entry):

    if algorithm != "KNN":
        return None

    if "scaler" in entry:
        return entry["scaler"]

    if "knn_scalers" not in globals():
        raise RuntimeError(
            "KNN scaler sozlugu bulunamadi."
        )

    return globals()["knn_scalers"][asset]


def export_encode_labels(values):

    mapping = {
        "Dusus": -1,
        "Düşüş": -1,
        "Sabit": 0,
        "Yukselis": 1,
        "Yükseliş": 1,
        "-1": -1,
        "0": 0,
        "1": 1,
        "-1.0": -1,
        "0.0": 0,
        "1.0": 1
    }

    result = []

    for value in np.asarray(values).reshape(-1):

        key = str(value).strip()

        if key not in mapping:
            raise ValueError(
                f"Bilinmeyen sinif etiketi: {value}"
            )

        result.append(mapping[key])

    return np.asarray(result, dtype=np.int64)


# ============================================================
# 4. ID3 EGITIM ESİKLERINI SAKLA
# ============================================================

def export_id3_thresholds(asset):

    frame = train_data.loc[
        train_data["asset"] == asset
    ].copy()

    frame = frame.dropna(
        subset=EXPORT_FEATURES + [EXPORT_TARGET]
    )

    finite_mask = np.isfinite(
        frame[EXPORT_FEATURES].to_numpy(
            dtype=float
        )
    ).all(axis=1)

    frame = frame.loc[finite_mask]

    thresholds = {}

    for feature in EXPORT_FEATURES:

        thresholds[feature] = [
            float(frame[feature].quantile(1 / 3)),
            float(frame[feature].quantile(2 / 3))
        ]

    return thresholds


# ============================================================
# 5. BAGIMSIZ TAHMIN FONKSIYONU
# ============================================================

def export_predict(bundle, frame):

    import numpy as np
    import pandas as pd

    features = bundle["features"]
    algorithm = bundle["algorithm"]
    model = bundle["model"]

    missing = [
        col for col in features
        if col not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Eksik ozellikler: {missing}"
        )

    X = frame[features].copy()

    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Tahmin verisinde NaN veya sonsuz deger var."
        )

    if algorithm == "ID3":

        X_discrete = pd.DataFrame(index=X.index)

        for feature in features:

            q1, q2 = bundle[
                "id3_thresholds"
            ][feature]

            X_discrete[feature] = np.where(
                X[feature] <= q1,
                "Dusuk",
                np.where(
                    X[feature] <= q2,
                    "Orta",
                    "Yuksek"
                )
            )

        raw = model.predict(X_discrete)

    elif algorithm == "KNN":

        scaler = bundle["scaler"]

        if scaler is None:
            raise RuntimeError(
                "KNN scaler eksik."
            )

        X_scaled = scaler.transform(
            X.to_numpy(dtype=float)
        )

        raw = model.predict(X_scaled)

    elif algorithm == "XGBoost":

        raw = model.predict(
            X.to_numpy(dtype=float)
        )

        return np.asarray(
            raw, dtype=np.int64
        ).reshape(-1) - 1

    elif algorithm == "Random Forest":

        raw = model.predict(
            X.to_numpy(dtype=float)
        )

    elif algorithm == "Gini":

        input_mode = bundle.get(
            "input_mode", "numpy"
        )

        if input_mode == "dataframe":
            raw = model.predict(X)
        else:
            raw = model.predict(
                X.to_numpy(dtype=float)
            )

    else:
        raise ValueError(
            f"Desteklenmeyen algoritma: {algorithm}"
        )

    mapping = {
        "Dusus": -1,
        "Düşüş": -1,
        "Sabit": 0,
        "Yukselis": 1,
        "Yükseliş": 1,
        "-1": -1,
        "0": 0,
        "1": 1,
        "-1.0": -1,
        "0.0": 0,
        "1.0": 1
    }

    return np.asarray(
        [
            mapping[str(v).strip()]
            for v in np.asarray(raw).reshape(-1)
        ],
        dtype=np.int64
    )


# ============================================================
# 6. DOSYA BUTUNLUGU FONKSIYONU
# ============================================================

def export_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


# ============================================================
# 7. TEST TAHMINLERININ SUTUNLARINI BELIRLE
# ============================================================

def export_find_column(frame, candidates):

    for column in candidates:

        if column in frame.columns:
            return column

    raise RuntimeError(
        f"Beklenen sutun bulunamadi: {candidates}"
    )


actual_column = export_find_column(
    export_test_predictions,
    [
        "actual",
        "actual_direction",
        "y_true",
        "true_label",
        "actual_label"
    ]
)

predicted_column = export_find_column(
    export_test_predictions,
    [
        "predicted",
        "predicted_direction",
        "y_pred",
        "predicted_label",
        "prediction"
    ]
)

assert "date" in export_test_predictions.columns
assert "asset" in export_test_predictions.columns

export_test_predictions["date"] = pd.to_datetime(
    export_test_predictions["date"]
)

if "test_data" not in globals():

    if "cluster_test" not in globals():
        raise RuntimeError(
            "Test veri seti bulunamadi."
        )

    test_data = cluster_test.copy()

# ============================================================
# 8. MODEL PAKETLERINI HAZIRLA VE DOGRULA
# ============================================================

print("\n" + "=" * 70)
print("MODEL PAKETLERI HAZIRLANIYOR")
print("=" * 70)

export_bundles = {}
export_reference_frames = {}
export_reference_predictions = {}

for asset, algorithm in EXPORT_MODELS.items():

    print(f"\n{asset.upper()} - {algorithm}")

    model, entry = export_get_model(
        asset,
        algorithm
    )

    scaler = export_get_scaler(
        asset,
        algorithm,
        entry
    )

    reference = export_test_predictions.loc[
        export_test_predictions["asset"] == asset
    ].copy()

    reference = reference.sort_values(
        "date"
    ).reset_index(drop=True)

    source = test_data.loc[
        test_data["asset"] == asset
    ].copy()

    source["date"] = pd.to_datetime(
        source["date"]
    )

    assert not source["date"].duplicated().any()
    assert not reference["date"].duplicated().any()

    aligned = reference[["date"]].merge(
        source[["date"] + EXPORT_FEATURES],
        on="date",
        how="left",
        validate="one_to_one"
    )

    X_test = aligned[EXPORT_FEATURES].copy()

    assert len(X_test) == len(reference)

    assert np.isfinite(
        X_test.to_numpy(dtype=float)
    ).all()

    expected_predictions = export_encode_labels(
        reference[predicted_column]
    )

    actual = export_encode_labels(
        reference[actual_column]
    )

    metrics = export_test_results.loc[
        export_test_results["asset"] == asset
    ].iloc[0]

    bundle = {
        "project": "BorsaIQ",
        "version": "1.0.0",
        "asset": asset,
        "asset_name": EXPORT_NAMES[asset],
        "algorithm": algorithm,
        "model": model,
        "scaler": scaler,
        "features": EXPORT_FEATURES.copy(),
        "target": EXPORT_TARGET,
        "horizon": 1,
        "class_names": CLASS_NAMES.copy(),
        "id3_thresholds": (
            export_id3_thresholds(asset)
            if algorithm == "ID3"
            else None
        ),
        "input_mode": "numpy",
        "predict_function": export_predict,
        "test_metrics": {
            "samples": int(
                metrics["test_samples"]
            ),
            "accuracy": float(
                metrics["test_accuracy"]
            ),
            "balanced_accuracy": float(
                metrics["test_balanced_accuracy"]
            ),
            "macro_f1": float(
                metrics["test_macro_f1"]
            )
        },
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "educational_use": True
    }

    # Gini modelinin veri giris bicimini
    # mevcut tahminlerle dogrula.

    input_modes = (
        ["numpy", "dataframe"]
        if algorithm == "Gini"
        else ["numpy"]
    )

    matched = False
    errors = []

    for mode in input_modes:

        bundle["input_mode"] = mode

        try:

            predictions = export_predict(
                bundle,
                X_test
            )

            if np.array_equal(
                predictions,
                expected_predictions
            ):

                matched = True
                break

            errors.append(
                f"{mode}: tahminler eslesmedi"
            )

        except Exception as error:

            errors.append(
                f"{mode}: {error}"
            )

    if not matched:

        raise RuntimeError(
            f"{asset} - {algorithm}: "
            f"Asama 8.5 tahminleri yeniden "
            f"uretilemedi. {errors}"
        )

    calculated_accuracy = accuracy_score(
        actual,
        predictions
    )

    calculated_f1 = f1_score(
        actual,
        predictions,
        labels=[-1, 0, 1],
        average="macro",
        zero_division=0
    )

    assert np.isclose(
        calculated_accuracy,
        metrics["test_accuracy"],
        atol=0.0001
    )

    assert np.isclose(
        calculated_f1,
        metrics["test_macro_f1"],
        atol=0.0001
    )

    export_bundles[asset] = bundle

    export_reference_frames[asset] = X_test

    export_reference_predictions[
        asset
    ] = expected_predictions

    print("Test kaydi:", len(X_test))
    print("Accuracy:", round(calculated_accuracy, 4))
    print("Macro F1:", round(calculated_f1, 4))
    print("Tahmin eslesmesi: %100")
    print("Paket kontrolu: BASARILI")

assert len(export_bundles) == 6

# ============================================================
# 9. MODELLERI KAYDET
# ============================================================

print("\n" + "=" * 70)
print("MODELLER KAYDEDILIYOR")
print("=" * 70)

export_manifest_rows = []

for asset, bundle in export_bundles.items():

    model_path = MODEL_DIR / f"{asset}_model.pkl"

    temporary_path = MODEL_DIR / (
        f"{asset}_model.pkl.tmp"
    )

    # Cloudpickle, notebook icinde yazdigimiz
    # ozel algoritma siniflarini da saklar.

    with open(temporary_path, "wb") as file:

        cloudpickle.dump(bundle, file)

    # Kaydetmeden once gecici dosyayi yukle.

    with open(temporary_path, "rb") as file:

        loaded_bundle = cloudpickle.load(file)

    loaded_predictions = loaded_bundle[
        "predict_function"
    ](
        loaded_bundle,
        export_reference_frames[asset]
    )

    assert np.array_equal(
        loaded_predictions,
        export_reference_predictions[asset]
    ), f"Yeniden yukleme hatasi: {asset}"

    os.replace(
        temporary_path,
        model_path
    )

    file_hash = export_sha256(model_path)

    size_mb = (
        model_path.stat().st_size
        / (1024 ** 2)
    )

    export_manifest_rows.append({
        "asset": asset,
        "asset_name": bundle["asset_name"],
        "algorithm": bundle["algorithm"],
        "filename": model_path.name,
        "size_mb": round(size_mb, 4),
        "sha256": file_hash,
        "feature_count": len(
            bundle["features"]
        ),
        "test_samples": bundle[
            "test_metrics"
        ]["samples"],
        "test_accuracy": bundle[
            "test_metrics"
        ]["accuracy"],
        "test_balanced_accuracy": bundle[
            "test_metrics"
        ]["balanced_accuracy"],
        "test_macro_f1": bundle[
            "test_metrics"
        ]["macro_f1"],
        "reload_verified": True,
        "prediction_match_percent": 100.0
    })

    print(
        f"{asset:10s} | "
        f"{bundle['algorithm']:15s} | "
        f"{size_mb:.3f} MB | BASARILI"
    )

export_manifest_df = pd.DataFrame(
    export_manifest_rows
)

# ============================================================
# 10. MODEL BILGILERI VE ORTAM SURUMLERI
# ============================================================

import scipy
import xgboost

environment = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scipy": scipy.__version__,
    "scikit_learn": sklearn.__version__,
    "xgboost": xgboost.__version__,
    "cloudpickle": cloudpickle.__version__,
    "joblib": joblib.__version__
}

metadata = {
    "project": "BorsaIQ",
    "version": "1.0.0",
    "stage": "8.6",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "model_count": 6,
    "asset_count": 6,
    "feature_count": len(EXPORT_FEATURES),
    "features": EXPORT_FEATURES,
    "target": EXPORT_TARGET,
    "prediction_horizon": {
        "value": 1,
        "unit": "next_observation"
    },
    "classes": CLASS_NAMES,
    "environment": environment,
    "models": export_manifest_rows,
    "limitations": [
        "Finansal tahmin performansi sinirlidir.",
        "Yatirim tavsiyesi olarak kullanilamaz.",
        "Sabit sinifinda pozitif F1 elde edilmedi.",
        "Alti modelden dordu en guclu temel modeli gecti.",
        "Dolar/TL ve Euro/TL modelleri persistence temel modelinin gerisinde kaldi.",
        "Model secimleri test sonuclarina gore degistirilmedi.",
        "Gumus test verisinde sabit sinifi bulunmuyor.",
        "Pickle dosyalari yalnizca guvenilir kaynaklardan yuklenmelidir."
    ]
}

with open(
    MODEL_DIR / "model_registry.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        ensure_ascii=False,
        indent=4
    )

requirements = [
    f"numpy=={environment['numpy']}",
    f"pandas=={environment['pandas']}",
    f"scipy=={environment['scipy']}",
    f"scikit-learn=={environment['scikit_learn']}",
    f"xgboost=={environment['xgboost']}",
    f"cloudpickle=={environment['cloudpickle']}",
    f"joblib=={environment['joblib']}"
]

with open(
    MODEL_DIR / "requirements.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n".join(requirements) + "\n"
    )

# ============================================================
# 11. KAYDEDILEN MODELLERI YUKLEME FONKSIYONU
# ============================================================

def borsaiq_load_model(asset):

    if asset not in EXPORT_MODELS:
        raise ValueError(
            f"Gecersiz varlik: {asset}"
        )

    path = MODEL_DIR / f"{asset}_model.pkl"

    registry_path = (
        MODEL_DIR / "model_registry.json"
    )

    with open(
        registry_path,
        "r",
        encoding="utf-8"
    ) as file:

        registry = json.load(file)

    expected_hash = next(
        row["sha256"]
        for row in registry["models"]
        if row["asset"] == asset
    )

    if export_sha256(path) != expected_hash:

        raise RuntimeError(
            f"Dosya butunlugu hatasi: {asset}"
        )

    with open(path, "rb") as file:

        bundle = cloudpickle.load(file)

    return bundle


def borsaiq_predict(asset, feature_values):

    bundle = borsaiq_load_model(asset)

    if isinstance(feature_values, dict):

        frame = pd.DataFrame(
            [feature_values]
        )

    elif isinstance(
        feature_values,
        pd.DataFrame
    ):

        frame = feature_values.copy()

    else:

        frame = pd.DataFrame(
            feature_values,
            columns=bundle["features"]
        )

    predictions = bundle[
        "predict_function"
    ](
        bundle,
        frame
    )

    return pd.DataFrame({
        "asset": asset,
        "algorithm": bundle["algorithm"],
        "prediction": predictions,
        "direction": [
            bundle["class_names"][int(value)]
            for value in predictions
        ]
    })


# ============================================================
# 12. SON YENIDEN YUKLEME TESTI
# ============================================================

print("\n" + "=" * 70)
print("DISKTEN YENIDEN YUKLEME TESTI")
print("=" * 70)

export_reload_rows = []

for asset in EXPORT_MODELS:

    loaded = borsaiq_load_model(asset)

    result = borsaiq_predict(
        asset,
        export_reference_frames[asset]
    )

    predicted = result[
        "prediction"
    ].to_numpy()

    expected = export_reference_predictions[
        asset
    ]

    match_count = int(
        np.sum(predicted == expected)
    )

    match_percent = float(
        np.mean(predicted == expected) * 100
    )

    assert match_count == len(expected)

    export_reload_rows.append({
        "asset": asset,
        "algorithm": loaded["algorithm"],
        "checked_predictions": len(expected),
        "matching_predictions": match_count,
        "match_percent": match_percent,
        "status": "BASARILI"
    })

    print(
        f"{asset:10s} | "
        f"{match_count}/{len(expected)} | "
        f"%{match_percent:.2f} | BASARILI"
    )

export_reload_df = pd.DataFrame(
    export_reload_rows
)

assert len(export_reload_df) == 6

assert (
    export_reload_df[
        "matching_predictions"
    ].sum() == 5347
)

# ============================================================
# 13. RAPORLARI KAYDET
# ============================================================

export_manifest_df.to_csv(
    SAVE_REPORT_DIR / "model_manifest.csv",
    index=False
)

export_reload_df.to_csv(
    SAVE_REPORT_DIR / "model_reload_checks.csv",
    index=False
)

export_test_results.to_csv(
    SAVE_REPORT_DIR / "model_performance.csv",
    index=False
)

total_size = sum(
    path.stat().st_size
    for path in MODEL_DIR.glob("*_model.pkl")
) / (1024 ** 2)

summary = {
    "saved_models": len(export_manifest_df),
    "verified_models": len(export_reload_df),
    "verified_predictions": int(
        export_reload_df[
            "matching_predictions"
        ].sum()
    ),
    "prediction_match_percent": 100.0,
    "total_model_size_mb": round(
        total_size, 4
    ),
    "new_training": False,
    "model_selection_changed": False,
    "hyperparameters_changed": False,
    "project_progress_percent": 80.0,
    "completed_main_stages": 8,
    "total_main_stages": 10,
    "elapsed_seconds": round(
        time.time() - start_time, 2
    )
}

with open(
    SAVE_REPORT_DIR / "model_export_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        ensure_ascii=False,
        indent=4
    )

# ============================================================
# 14. GRADIO ICIN ORNEK TAHMIN TESTI
# ============================================================

print("\n" + "=" * 70)
print("GRADIO ICIN TAHMIN FONKSIYONU TESTI")
print("=" * 70)

sample_rows = []

for asset in EXPORT_MODELS:

    sample = export_reference_frames[
        asset
    ].tail(1)

    result = borsaiq_predict(
        asset,
        sample
    )

    sample_rows.append(
        result.iloc[0].to_dict()
    )

export_sample_df = pd.DataFrame(
    sample_rows
)

display(export_sample_df)

print(
    "\nNot: Bunlar gecmis test verisinden "
    "alinan teknik kontrol ornekleridir."
)

print(
    "Guncel piyasa tahmini degildir."
)

# ============================================================
# 15. GENEL SONUCLAR
# ============================================================

print("\nKAYDEDILEN MODELLER")

display(
    export_manifest_df[[
        "asset",
        "algorithm",
        "filename",
        "size_mb",
        "test_accuracy",
        "test_macro_f1",
        "reload_verified"
    ]]
)

print("\nYENIDEN YUKLEME SONUCLARI")

display(export_reload_df)

print("\nKAYDEDILEN DOSYALAR")

for path in sorted(MODEL_DIR.iterdir()):

    if path.is_file():

        print(
            f"{path.name:35s} | "
            f"{path.stat().st_size / 1024:.2f} KB"
        )

print("\n" + "=" * 70)
print("BORSAIQ - ASAMA 8.6 GENEL OZETI")
print("=" * 70)

print("Kaydedilen model:", len(export_manifest_df))
print("Dogrulanan model:", len(export_reload_df))
print("Dogrulanan tahmin: 5347")
print("Tahmin eslesmesi: %100")
print("Toplam model boyutu:", round(total_size, 3), "MB")
print("Yeni model egitimi: YAPILMADI")
print("Model secimi: DEGISTIRILMEDI")
print("Model parametreleri: DEGISTIRILMEDI")
print("KNN scaler: KAYDEDILDI")
print("ID3 esikleri: KAYDEDILDI")
print("SHA-256 kontrolu: BASARILI")
print("Model klasoru:", MODEL_DIR)
print("Rapor klasoru:", SAVE_REPORT_DIR)
print("Toplam sure:", round(time.time() - start_time, 2))
print("\nTUM KONTROLLER: BASARILI")
print("ASAMA 8.6 - MODEL KAYDETME TAMAMLANDI.")
print("ASAMA 8 - MODEL EGITIMI TAMAMLANDI.")
print("PROJE ILERLEMESI: %80")
print("TAMAMLANAN ANA ASAMA: 8/10")
print("SIRADAKI: ASAMA 9 - GRADIO ARAYUZU")
print("=" * 70)
