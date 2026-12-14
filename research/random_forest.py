# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 59
# ============================================================
# BORSAIQ - ASAMA 8.2
# RANDOM FOREST CLASSIFIER
# ============================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from itertools import product
from IPython.display import display

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

stage82_start = time.time()

RF_REPORT_DIR = Path(
    "/content/drive/MyDrive/BorsaIQ/reports/machine_learning"
)

RF_REPORT_DIR.mkdir(parents=True, exist_ok=True)

RF_ASSETS = [
    "brent",
    "eur_try",
    "gold",
    "silver",
    "usd_try",
    "wti"
]

RF_ASSET_NAMES = {
    "brent": "Brent Petrol",
    "eur_try": "Euro/TL",
    "gold": "Altin",
    "silver": "Gumus",
    "usd_try": "Dolar/TL",
    "wti": "WTI Petrol"
}

RF_FEATURES = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

RF_TARGET = "target_direction_1"

RF_CLASSES = np.array([-1, 0, 1])
RF_CLASS_NAMES = ["Dusus", "Sabit", "Yukselis"]

RF_N_ESTIMATORS = [100, 200, 300]
RF_MAX_DEPTH = [3, 6, 10]
RF_MIN_SAMPLES_LEAF = [5, 20]
RF_CLASS_WEIGHTS = [None, "balanced"]

RF_CONFIGS = list(product(
    RF_N_ESTIMATORS,
    RF_MAX_DEPTH,
    RF_MIN_SAMPLES_LEAF,
    RF_CLASS_WEIGHTS
))

RF_RANDOM_STATE = 42

print("=" * 65)
print("BORSAIQ - ASAMA 8.2")
print("RANDOM FOREST CLASSIFIER")
print("=" * 65)

print("\nVarlik sayisi:", len(RF_ASSETS))
print("Ozellik sayisi:", len(RF_FEATURES))
print("Agac sayilari:", RF_N_ESTIMATORS)
print("Maksimum derinlikler:", RF_MAX_DEPTH)
print("Minimum yaprak ornekleri:", RF_MIN_SAMPLES_LEAF)
print("Sinif agirliklari:", RF_CLASS_WEIGHTS)
print("Varlik basina konfigurasyon:", len(RF_CONFIGS))
print("Toplam konfigurasyon:", len(RF_CONFIGS) * len(RF_ASSETS))

# ============================================================
# 1. VERI KONTROLU
# ============================================================

assert "train_data" in globals(), "train_data bulunamadi."
assert "validation_data" in globals(), "validation_data bulunamadi."

rf_required_columns = [
    "asset",
    "date",
    RF_TARGET
] + RF_FEATURES

for frame_name, frame in [
    ("train_data", train_data),
    ("validation_data", validation_data)
]:
    missing = [
        col for col in rf_required_columns
        if col not in frame.columns
    ]

    assert not missing, (
        f"{frame_name} eksik sutunlar: {missing}"
    )

print("\nVeri sutunlari kontrolu: BASARILI")


def rf_encode_labels(values):
    series = pd.Series(values)

    mapping = {
        "Dusus": -1,
        "Düşüş": -1,
        "Sabit": 0,
        "Yukselis": 1,
        "Yükseliş": 1,
        "-1": -1,
        "0": 0,
        "1": 1
    }

    if pd.api.types.is_numeric_dtype(series):
        encoded = pd.to_numeric(series, errors="raise")
    else:
        encoded = series.map(mapping)

    assert encoded.notna().all(), "Bilinmeyen hedef etiketi."
    assert set(encoded.unique()).issubset(
        set(RF_CLASSES)
    ), "Gecersiz sinif etiketi."

    return encoded.to_numpy(dtype=np.int64)


# ============================================================
# 2. SONUC DEPOLARI
# ============================================================

rf_models = {}
rf_confusion_matrices = {}
rf_validation_predictions = {}

rf_result_rows = []
rf_optimization_rows = []
rf_prediction_rows = []
rf_importance_rows = []
rf_class_report_rows = []

# Onceki asamadaki ornek sayilari
# Karsilastirmanin ayni veri bolumlerinde yapilmasi icin.

RF_EXPECTED_COUNTS = {
    "brent": (3325, 722),
    "eur_try": (3816, 828),
    "gold": (4567, 988),
    "silver": (4567, 989),
    "usd_try": (3816, 828),
    "wti": (4572, 969)
}

# ============================================================
# 3. RANDOM FOREST EGITIMI VE OPTIMIZASYON
# ============================================================

for asset in RF_ASSETS:

    asset_start = time.time()

    print("\n" + "=" * 65)
    print(asset.upper(), "EGITILIYOR")
    print("=" * 65)

    rf_train = (
        train_data.loc[train_data["asset"] == asset]
        .copy()
        .sort_values("date")
        .dropna(subset=RF_FEATURES + [RF_TARGET])
        .reset_index(drop=True)
    )

    rf_val = (
        validation_data.loc[validation_data["asset"] == asset]
        .copy()
        .sort_values("date")
        .dropna(subset=RF_FEATURES + [RF_TARGET])
        .reset_index(drop=True)
    )

    assert len(rf_train) > 0
    assert len(rf_val) > 0

    assert (
        pd.to_datetime(rf_train["date"]).max()
        <
        pd.to_datetime(rf_val["date"]).min()
    ), "Kronolojik veri ayrimi hatasi."

    expected_train, expected_val = RF_EXPECTED_COUNTS[asset]

    assert len(rf_train) == expected_train, (
        f"{asset}: Egitim kayit sayisi onceki asamadan farkli."
    )

    assert len(rf_val) == expected_val, (
        f"{asset}: Dogrulama kayit sayisi onceki asamadan farkli."
    )

    X_rf_train = rf_train[RF_FEATURES].to_numpy(
        dtype=np.float64
    )

    X_rf_val = rf_val[RF_FEATURES].to_numpy(
        dtype=np.float64
    )

    y_rf_train = rf_encode_labels(rf_train[RF_TARGET])
    y_rf_val = rf_encode_labels(rf_val[RF_TARGET])

    assert np.isfinite(X_rf_train).all()
    assert np.isfinite(X_rf_val).all()
    assert set(y_rf_train) == set(RF_CLASSES)

    print("Egitim kaydi:", len(rf_train))
    print("Dogrulama kaydi:", len(rf_val))

    # --------------------------------------------------------
    # Temel model: egitim verisinin cogunluk sinifi
    # --------------------------------------------------------

    majority_class = int(
        pd.Series(y_rf_train).value_counts().idxmax()
    )

    baseline_pred = np.full(
        len(y_rf_val),
        majority_class
    )

    baseline_acc = accuracy_score(
        y_rf_val,
        baseline_pred
    )

    baseline_bal_acc = balanced_accuracy_score(
        y_rf_val,
        baseline_pred
    )

    baseline_f1 = f1_score(
        y_rf_val,
        baseline_pred,
        labels=RF_CLASSES,
        average="macro",
        zero_division=0
    )

    # --------------------------------------------------------
    # Parametre optimizasyonu
    # --------------------------------------------------------

    best_score = None
    best_model = None
    best_params = None
    best_predictions = None
    best_metrics = None

    for config_index, config in enumerate(
        RF_CONFIGS,
        start=1
    ):

        n_estimators, max_depth, min_leaf, class_weight = config

        config_start = time.time()

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            max_features="sqrt",
            class_weight=class_weight,
            random_state=RF_RANDOM_STATE,
            n_jobs=-1
        )

        model.fit(X_rf_train, y_rf_train)

        predictions = model.predict(X_rf_val)

        acc = accuracy_score(
            y_rf_val,
            predictions
        )

        bal_acc = balanced_accuracy_score(
            y_rf_val,
            predictions
        )

        macro_f1 = f1_score(
            y_rf_val,
            predictions,
            labels=RF_CLASSES,
            average="macro",
            zero_division=0
        )

        elapsed = time.time() - config_start

        weight_name = (
            "none" if class_weight is None
            else class_weight
        )

        result = {
            "asset": asset,
            "algorithm": "Random Forest",
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_leaf,
            "class_weight": weight_name,
            "validation_accuracy": acc,
            "validation_balanced_accuracy": bal_acc,
            "validation_macro_f1": macro_f1,
            "training_seconds": elapsed
        }

        rf_optimization_rows.append(result)

        # Oncelik: Macro F1
        # Esitlik halinde Balanced Accuracy ve Accuracy.
        # Tam esitlikte daha basit model.

        score = (
            macro_f1,
            bal_acc,
            acc,
            -max_depth,
            -n_estimators,
            min_leaf
        )

        if best_score is None or score > best_score:

            best_score = score
            best_model = model
            best_params = config
            best_predictions = predictions.copy()
            best_metrics = result.copy()

        if config_index % 6 == 0:
            print(
                f"Konfigurasyon: "
                f"{config_index}/{len(RF_CONFIGS)}"
                f" | En iyi Macro F1: {best_score[0]:.4f}"
            )

    # --------------------------------------------------------
    # En iyi modelin kontrolu
    # --------------------------------------------------------

    rf_models[asset] = best_model

    final_pred = best_model.predict(X_rf_val)

    assert np.array_equal(
        final_pred,
        best_predictions
    )

    raw_probabilities = best_model.predict_proba(X_rf_val)

    probabilities = np.zeros(
        (len(X_rf_val), len(RF_CLASSES))
    )

    for class_index, class_value in enumerate(
        best_model.classes_
    ):
        target_index = np.where(
            RF_CLASSES == class_value
        )[0][0]

        probabilities[:, target_index] = (
            raw_probabilities[:, class_index]
        )

    assert np.isfinite(probabilities).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )

    assert np.array_equal(
        RF_CLASSES[np.argmax(probabilities, axis=1)],
        final_pred
    )

    matrix = confusion_matrix(
        y_rf_val,
        final_pred,
        labels=RF_CLASSES
    )

    assert matrix.sum() == len(y_rf_val)

    rf_confusion_matrices[asset] = matrix

    # --------------------------------------------------------
    # Sonuc tablosu
    # --------------------------------------------------------

    best_metrics.update({
        "train_samples": len(rf_train),
        "validation_samples": len(rf_val),
        "baseline_accuracy": baseline_acc,
        "baseline_balanced_accuracy": baseline_bal_acc,
        "baseline_macro_f1": baseline_f1,
        "accuracy_gain_pp": (
            best_metrics["validation_accuracy"] -
            baseline_acc
        ) * 100,
        "macro_f1_gain": (
            best_metrics["validation_macro_f1"] -
            baseline_f1
        ),
        "total_seconds": time.time() - asset_start
    })

    rf_result_rows.append(best_metrics)

    # --------------------------------------------------------
    # Tahmin kayitlari
    # --------------------------------------------------------

    asset_predictions = pd.DataFrame({
        "date": rf_val["date"].to_numpy(),
        "asset": asset,
        "actual": y_rf_val,
        "predicted": final_pred,
        "prob_down": probabilities[:, 0],
        "prob_flat": probabilities[:, 1],
        "prob_up": probabilities[:, 2]
    })

    rf_validation_predictions[asset] = asset_predictions
    rf_prediction_rows.append(asset_predictions)

    # --------------------------------------------------------
    # Ozellik onemleri
    # --------------------------------------------------------

    for feature, importance in zip(
        RF_FEATURES,
        best_model.feature_importances_
    ):
        rf_importance_rows.append({
            "asset": asset,
            "feature": feature,
            "importance": importance
        })

    # --------------------------------------------------------
    # Sinif bazinda performans
    # --------------------------------------------------------

    report = classification_report(
        y_rf_val,
        final_pred,
        labels=RF_CLASSES,
        target_names=RF_CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    for class_name in RF_CLASS_NAMES:
        rf_class_report_rows.append({
            "asset": asset,
            "class_name": class_name,
            **report[class_name]
        })

    print("\nEn iyi parametreler:")

    print("Agac sayisi:", best_params[0])
    print("Maksimum derinlik:", best_params[1])
    print("Minimum yaprak ornegi:", best_params[2])
    print("Sinif agirligi:", best_params[3])

    print(
        "Accuracy:",
        round(best_metrics["validation_accuracy"], 4)
    )

    print(
        "Balanced Accuracy:",
        round(best_metrics["validation_balanced_accuracy"], 4)
    )

    print(
        "Macro F1:",
        round(best_metrics["validation_macro_f1"], 4)
    )

    print(
        "Temel model Macro F1:",
        round(baseline_f1, 4)
    )

    print("Model kontrolu: BASARILI")

# ============================================================
# 4. SONUC TABLOLARI
# ============================================================

rf_results_df = pd.DataFrame(rf_result_rows)

rf_optimization_df = pd.DataFrame(
    rf_optimization_rows
)

rf_predictions_df = pd.concat(
    rf_prediction_rows,
    ignore_index=True
)

rf_importance_df = pd.DataFrame(
    rf_importance_rows
)

rf_class_report_df = pd.DataFrame(
    rf_class_report_rows
)

assert len(rf_results_df) == 6
assert len(rf_optimization_df) == 216
assert len(rf_predictions_df) == 5324
assert len(rf_importance_df) == 48
assert len(rf_class_report_df) == 18

print("\nRANDOM FOREST SONUCLARI")
display(rf_results_df.round(4))

print("\nPARAMETRE OPTIMIZASYON SONUCLARI")
display(rf_optimization_df.round(4))

print("\nSINIF BAZINDA PERFORMANS")
display(rf_class_report_df.round(4))

# ============================================================
# 5. GRAFIKLER
# ============================================================

sns.set_theme(style="whitegrid")

# ------------------------------------------------------------
# Grafik 1: Parametre optimizasyonu
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for ax, asset in zip(axes.flat, RF_ASSETS):

    subset = rf_optimization_df[
        rf_optimization_df["asset"] == asset
    ]

    heatmap_data = subset.pivot_table(
        index="max_depth",
        columns="n_estimators",
        values="validation_macro_f1",
        aggfunc="max"
    )

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        ax=ax
    )

    ax.set_title(RF_ASSET_NAMES[asset])
    ax.set_xlabel("Agac sayisi")
    ax.set_ylabel("Maksimum derinlik")

fig.suptitle(
    "BorsaIQ - Random Forest Optimizasyonu",
    fontsize=17
)

plt.tight_layout()

plt.savefig(
    RF_REPORT_DIR / "rf_optimization.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ------------------------------------------------------------
# Grafik 2: Confusion Matrix
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for ax, asset in zip(axes.flat, RF_ASSETS):

    sns.heatmap(
        rf_confusion_matrices[asset],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=RF_CLASS_NAMES,
        yticklabels=RF_CLASS_NAMES,
        cbar=False,
        ax=ax
    )

    ax.set_title(RF_ASSET_NAMES[asset])
    ax.set_xlabel("Tahmin edilen sinif")
    ax.set_ylabel("Gercek sinif")

fig.suptitle(
    "BorsaIQ - Random Forest Confusion Matrix",
    fontsize=17
)

plt.tight_layout()

plt.savefig(
    RF_REPORT_DIR / "rf_confusion_matrices.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ------------------------------------------------------------
# Grafik 3: Temel model karsilastirmasi
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(13, 6))

x = np.arange(len(RF_ASSETS))
width = 0.36

ax.bar(
    x - width / 2,
    rf_results_df["validation_macro_f1"],
    width,
    label="Random Forest",
    color="seagreen"
)

ax.bar(
    x + width / 2,
    rf_results_df["baseline_macro_f1"],
    width,
    label="Temel Model",
    color="steelblue"
)

ax.set_xticks(x)
ax.set_xticklabels([
    RF_ASSET_NAMES[a] for a in RF_ASSETS
])

ax.set_ylim(0, 1)
ax.set_ylabel("Macro F1")
ax.set_title("Random Forest - Temel Model Karsilastirmasi")
ax.legend()

plt.tight_layout()

plt.savefig(
    RF_REPORT_DIR / "rf_baseline_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ------------------------------------------------------------
# Grafik 4: Sinif bazinda F1
# ------------------------------------------------------------

rf_class_heatmap = rf_class_report_df.pivot(
    index="asset",
    columns="class_name",
    values="f1-score"
).reindex(
    index=RF_ASSETS,
    columns=RF_CLASS_NAMES
)

plt.figure(figsize=(11, 6))

sns.heatmap(
    rf_class_heatmap,
    annot=True,
    fmt=".4f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1
)

plt.title("Random Forest - Sinif Bazinda F1")
plt.tight_layout()

plt.savefig(
    RF_REPORT_DIR / "rf_class_f1.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ------------------------------------------------------------
# Grafik 5: Ortalama ozellik onemleri
# ------------------------------------------------------------

rf_mean_importance = (
    rf_importance_df
    .groupby("feature")["importance"]
    .mean()
    .sort_values(ascending=True)
)

plt.figure(figsize=(12, 6))

rf_mean_importance.plot(
    kind="barh",
    color="steelblue"
)

plt.title("Random Forest - Ortalama Ozellik Onemleri")
plt.xlabel("Ortalama onem")
plt.ylabel("Ozellik")
plt.tight_layout()

plt.savefig(
    RF_REPORT_DIR / "rf_feature_importance.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ------------------------------------------------------------
# Grafik 6: Varlik bazinda ozellik onemleri
# ------------------------------------------------------------

rf_importance_heatmap = rf_importance_df.pivot(
    index="feature",
    columns="asset",
    values="importance"
).reindex(columns=RF_ASSETS)

plt.figure(figsize=(13, 7))

sns.heatmap(
    rf_importance_heatmap,
    annot=True,
    fmt=".4f",
    cmap="Blues"
)

plt.title("Random Forest - Varlik Bazinda Ozellik Onemleri")
plt.tight_layout()

plt.savefig(
    RF_REPORT_DIR / "rf_asset_feature_importance.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ============================================================
# 6. RAPORLARI KAYDET
# ============================================================

rf_csv_files = {
    "rf_model_results.csv": rf_results_df,
    "rf_optimization_results.csv": rf_optimization_df,
    "rf_validation_predictions.csv": rf_predictions_df,
    "rf_feature_importance.csv": rf_importance_df,
    "rf_classification_report.csv": rf_class_report_df
}

for filename, dataframe in rf_csv_files.items():

    dataframe.to_csv(
        RF_REPORT_DIR / filename,
        index=False
    )

    print("Kaydedildi:", filename)

# ============================================================
# 7. GENEL OZET
# ============================================================

rf_mean_accuracy = (
    rf_results_df["validation_accuracy"].mean()
)

rf_mean_balanced_accuracy = (
    rf_results_df["validation_balanced_accuracy"].mean()
)

rf_mean_macro_f1 = (
    rf_results_df["validation_macro_f1"].mean()
)

rf_baseline_wins = int(
    (
        rf_results_df["validation_macro_f1"]
        >
        rf_results_df["baseline_macro_f1"]
    ).sum()
)

rf_accuracy_wins = int(
    (
        rf_results_df["validation_accuracy"]
        >
        rf_results_df["baseline_accuracy"]
    ).sum()
)

rf_balanced_selected = int(
    (
        rf_results_df["class_weight"] == "balanced"
    ).sum()
)

rf_flat_success = int(
    (
        rf_class_report_df.loc[
            rf_class_report_df["class_name"] == "Sabit",
            "f1-score"
        ] > 0
    ).sum()
)

print("\n" + "=" * 65)
print("BORSAIQ - ASAMA 8.2 GENEL OZETI")
print("=" * 65)

print("Secilen model:", len(rf_models))
print("Denenen konfigurasyon:", len(rf_optimization_df))

print(
    "Toplam egitim kaydi:",
    rf_results_df["train_samples"].sum()
)

print(
    "Toplam dogrulama kaydi:",
    rf_results_df["validation_samples"].sum()
)

print(
    "Ortalama Accuracy (%):",
    round(rf_mean_accuracy * 100, 4)
)

print(
    "Ortalama Balanced Accuracy (%):",
    round(rf_mean_balanced_accuracy * 100, 4)
)

print(
    "Ortalama Macro F1:",
    round(rf_mean_macro_f1, 4)
)

print(
    "Macro F1 ile temel modeli gecen:",
    rf_baseline_wins, "/ 6"
)

print(
    "Accuracy ile temel modeli gecen:",
    rf_accuracy_wins, "/ 6"
)

print(
    "Balanced agirlik secilen model:",
    rf_balanced_selected, "/ 6"
)

print(
    "Sabit sinifinda pozitif F1:",
    rf_flat_success, "/ 6"
)

print("Onceki KNN ortalama Macro F1: 0.3761")
print("Onceki Logistic Regression Macro F1: 0.3370")

print(
    "KNN ile Macro F1 farki:",
    round(rf_mean_macro_f1 - 0.3761, 4)
)

print(
    "Logistic Regression ile Macro F1 farki:",
    round(rf_mean_macro_f1 - 0.3370, 4)
)

print(
    "Toplam islem suresi (saniye):",
    round(time.time() - stage82_start, 2)
)

print("Olusturulan CSV: 5")
print("Olusturulan grafik: 6")
print("Test verisi: Kullanilmadi")
print("Rapor klasoru:", RF_REPORT_DIR)

print("\nTum kontroller: BASARILI")
print("ASAMA 8.2 - RANDOM FOREST TAMAMLANDI.")
print("PROJE ILERLEMESI: %73.3")
print("SIRADAKI: ASAMA 8.3 - XGBOOST")
