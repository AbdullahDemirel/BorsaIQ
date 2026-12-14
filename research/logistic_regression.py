# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 58
# ============================================================
# BORSAIQ - ASAMA 8.1
# LOGISTIC REGRESSION
# ============================================================

import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

start_time = time.time()

ML_REPORT_DIR = Path(
    "/content/drive/MyDrive/BorsaIQ/reports/machine_learning"
)

ML_REPORT_DIR.mkdir(parents=True, exist_ok=True)

ML_ASSETS = [
    "brent",
    "eur_try",
    "gold",
    "silver",
    "usd_try",
    "wti"
]

ML_FEATURES = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

ML_TARGET = "target_direction_1"
ML_CLASSES = [-1, 0, 1]

ML_ASSET_NAMES = {
    "brent": "Brent Petrol",
    "eur_try": "Euro/TL",
    "gold": "Altin",
    "silver": "Gumus",
    "usd_try": "Dolar/TL",
    "wti": "WTI Petrol"
}

C_VALUES = [0.001, 0.01, 0.1, 1, 10, 100]

CLASS_WEIGHTS = [
    None,
    "balanced"
]

# ============================================================
# 1. VERI KONTROLLERI
# ============================================================

required_columns = [
    "date",
    "asset",
    ML_TARGET
] + ML_FEATURES

assert "train_data" in globals(), \
    "train_data bulunamadi."

assert "validation_data" in globals(), \
    "validation_data bulunamadi."

for dataset in [train_data, validation_data]:

    missing_columns = [
        col for col in required_columns
        if col not in dataset.columns
    ]

    assert not missing_columns, \
        f"Eksik sutunlar: {missing_columns}"

print("=" * 65)
print("BORSAIQ - ASAMA 8.1")
print("LOGISTIC REGRESSION")
print("=" * 65)

print("\nVarlik sayisi:", len(ML_ASSETS))
print("Ozellik sayisi:", len(ML_FEATURES))
print("C degerleri:", C_VALUES)
print("Sinif agirliklari:", CLASS_WEIGHTS)

print(
    "Toplam konfigurasyon:",
    len(ML_ASSETS) *
    len(C_VALUES) *
    len(CLASS_WEIGHTS)
)

print("Veri sutunlari kontrolu: BASARILI")

# ============================================================
# 2. YARDIMCI FONKSIYONLAR
# ============================================================

def ml_prepare_target(series):

    numeric = pd.to_numeric(
        series,
        errors="coerce"
    )

    if numeric.notna().all():
        result = numeric.to_numpy()

    else:

        mapping = {
            "dusus": -1,
            "düşüş": -1,
            "sabit": 0,
            "yukselis": 1,
            "yükseliş": 1
        }

        result = (
            series.astype(str)
            .str.strip()
            .str.lower()
            .map(mapping)
            .to_numpy()
        )

    assert np.isfinite(result).all(), \
        "Gecersiz hedef degeri."

    assert set(np.unique(result)).issubset(
        set(ML_CLASSES)
    ), "Beklenmeyen sinif."

    return result.astype(int)


def ml_classification_metrics(y_true, y_pred):

    return {
        "validation_accuracy": accuracy_score(
            y_true, y_pred
        ),
        "validation_balanced_accuracy":
            balanced_accuracy_score(
                y_true, y_pred
            ),
        "validation_macro_f1": f1_score(
            y_true,
            y_pred,
            labels=ML_CLASSES,
            average="macro",
            zero_division=0
        )
    }


# ============================================================
# 3. SONUC DEPOLARI
# ============================================================

logistic_models = {}
logistic_confusion_matrices = {}

logistic_result_rows = []
logistic_optimization_rows = []
logistic_prediction_rows = []
logistic_coefficient_rows = []
logistic_class_rows = []

# ============================================================
# 4. VARLIK BAZINDA MODEL EGITIMI
# ============================================================

for asset in ML_ASSETS:

    asset_start = time.time()

    print("\n" + "=" * 65)
    print(asset.upper(), "EGITILIYOR")
    print("=" * 65)

    train_asset = (
        train_data[
            train_data["asset"] == asset
        ]
        .sort_values("date")
        .copy()
    )

    val_asset = (
        validation_data[
            validation_data["asset"] == asset
        ]
        .sort_values("date")
        .copy()
    )

    assert len(train_asset) > 0
    assert len(val_asset) > 0

    assert (
        pd.to_datetime(train_asset["date"]).max()
        <
        pd.to_datetime(val_asset["date"]).min()
    ), "Kronolojik veri hatasi."

    X_train = train_asset[ML_FEATURES].to_numpy(
        dtype=float
    )

    X_val = val_asset[ML_FEATURES].to_numpy(
        dtype=float
    )

    y_train = ml_prepare_target(
        train_asset[ML_TARGET]
    )

    y_val = ml_prepare_target(
        val_asset[ML_TARGET]
    )

    assert np.isfinite(X_train).all()
    assert np.isfinite(X_val).all()

    assert set(np.unique(y_train)) == set(
        ML_CLASSES
    )

    assert set(np.unique(y_val)) == set(
        ML_CLASSES
    )

    print("Egitim kaydi:", len(X_train))
    print("Dogrulama kaydi:", len(X_val))

    # Egitim verisinin cogunluk sinifi
    majority_class = int(
        pd.Series(y_train).value_counts().idxmax()
    )

    baseline_pred = np.full(
        len(y_val),
        majority_class
    )

    baseline_metrics = ml_classification_metrics(
        y_val,
        baseline_pred
    )

    best_model = None
    best_result = None
    best_score = None

    # --------------------------------------------------------
    # Parametre optimizasyonu
    # --------------------------------------------------------

    for c_value in C_VALUES:

        for class_weight in CLASS_WEIGHTS:

            model = Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=c_value,
                        class_weight=class_weight,
                        solver="lbfgs",
                        max_iter=3000,
                        random_state=42
                    )
                )
            ])

            fit_start = time.time()

            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

            metrics = ml_classification_metrics(
                y_val,
                predictions
            )

            weight_name = (
                "balanced"
                if class_weight == "balanced"
                else "none"
            )

            result = {
                "asset": asset,
                "algorithm": "Logistic Regression",
                "C": c_value,
                "class_weight": weight_name,
                **metrics,
                "training_seconds":
                    time.time() - fit_start
            }

            logistic_optimization_rows.append(
                result.copy()
            )

            score = (
                metrics["validation_macro_f1"],
                metrics[
                    "validation_balanced_accuracy"
                ],
                metrics["validation_accuracy"]
            )

            if best_score is None or score > best_score:

                best_score = score
                best_model = model
                best_result = result.copy()

    # --------------------------------------------------------
    # Secilen model
    # --------------------------------------------------------

    logistic_models[asset] = best_model

    predictions = best_model.predict(X_val)

    probabilities = best_model.predict_proba(
        X_val
    )

    classifier = best_model.named_steps[
        "classifier"
    ]

    assert list(classifier.classes_) == ML_CLASSES

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )

    assert len(predictions) == len(y_val)

    # --------------------------------------------------------
    # Performans sonuclari
    # --------------------------------------------------------

    best_result.update({

        "train_samples": len(X_train),

        "validation_samples": len(X_val),

        "baseline_accuracy":
            baseline_metrics[
                "validation_accuracy"
            ],

        "baseline_balanced_accuracy":
            baseline_metrics[
                "validation_balanced_accuracy"
            ],

        "baseline_macro_f1":
            baseline_metrics[
                "validation_macro_f1"
            ],

        "accuracy_gain_pp": 100 * (
            best_result["validation_accuracy"]
            -
            baseline_metrics["validation_accuracy"]
        ),

        "macro_f1_gain": (
            best_result["validation_macro_f1"]
            -
            baseline_metrics["validation_macro_f1"]
        ),

        "total_seconds":
            time.time() - asset_start
    })

    logistic_result_rows.append(best_result)

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=ML_CLASSES
    )

    logistic_confusion_matrices[asset] = cm

    # --------------------------------------------------------
    # Sinif bazinda performans
    # --------------------------------------------------------

    class_report = classification_report(
        y_val,
        predictions,
        labels=ML_CLASSES,
        target_names=[
            "Dusus",
            "Sabit",
            "Yukselis"
        ],
        output_dict=True,
        zero_division=0
    )

    for class_name in [
        "Dusus",
        "Sabit",
        "Yukselis"
    ]:

        logistic_class_rows.append({
            "asset": asset,
            "class_name": class_name,
            **class_report[class_name]
        })

    # --------------------------------------------------------
    # Tahmin kayitlari
    # --------------------------------------------------------

    for i, date in enumerate(
        val_asset["date"].to_numpy()
    ):

        logistic_prediction_rows.append({

            "date": date,
            "asset": asset,

            "actual": int(y_val[i]),

            "predicted": int(predictions[i]),

            "probability_down":
                probabilities[i, 0],

            "probability_flat":
                probabilities[i, 1],

            "probability_up":
                probabilities[i, 2]
        })

    # --------------------------------------------------------
    # Model katsayilari
    # --------------------------------------------------------

    for class_index, class_value in enumerate(
        classifier.classes_
    ):

        for feature_index, feature in enumerate(
            ML_FEATURES
        ):

            coefficient = classifier.coef_[
                class_index,
                feature_index
            ]

            logistic_coefficient_rows.append({

                "asset": asset,

                "class_value": int(class_value),

                "feature": feature,

                "coefficient": coefficient,

                "absolute_coefficient":
                    abs(coefficient)
            })

    print("\nEn iyi C:", best_result["C"])

    print(
        "Sinif agirligi:",
        best_result["class_weight"]
    )

    print(
        "Accuracy:",
        round(
            best_result["validation_accuracy"],
            4
        )
    )

    print(
        "Balanced Accuracy:",
        round(
            best_result[
                "validation_balanced_accuracy"
            ],
            4
        )
    )

    print(
        "Macro F1:",
        round(
            best_result["validation_macro_f1"],
            4
        )
    )

    print(
        "Temel model Macro F1:",
        round(
            best_result["baseline_macro_f1"],
            4
        )
    )

    print("Model kontrolu: BASARILI")

# ============================================================
# 5. SONUC TABLOLARI
# ============================================================

logistic_results_df = pd.DataFrame(
    logistic_result_rows
)

logistic_optimization_df = pd.DataFrame(
    logistic_optimization_rows
)

logistic_predictions_df = pd.DataFrame(
    logistic_prediction_rows
)

logistic_coefficients_df = pd.DataFrame(
    logistic_coefficient_rows
)

logistic_class_report_df = pd.DataFrame(
    logistic_class_rows
)

assert len(logistic_results_df) == 6
assert len(logistic_optimization_df) == 72

assert len(logistic_predictions_df) == (
    logistic_results_df[
        "validation_samples"
    ].sum()
)

print("\nLOGISTIC REGRESSION SONUCLARI")

display(
    logistic_results_df.round(4)
)

print("\nPARAMETRE OPTIMIZASYON SONUCLARI")

display(
    logistic_optimization_df.round(4)
)

print("\nSINIF BAZINDA PERFORMANS")

display(
    logistic_class_report_df.round(4)
)

# ============================================================
# 6. PARAMETRE OPTIMIZASYON GRAFIKLERI
# ============================================================

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(
    2, 3,
    figsize=(19, 10)
)

for ax, asset in zip(
    axes.flat,
    ML_ASSETS
):

    subset = logistic_optimization_df[
        logistic_optimization_df["asset"] == asset
    ]

    for weight in ["none", "balanced"]:

        weight_data = subset[
            subset["class_weight"] == weight
        ].sort_values("C")

        ax.plot(
            weight_data["C"],
            weight_data["validation_macro_f1"],
            marker="o",
            label=weight
        )

    best = logistic_results_df[
        logistic_results_df["asset"] == asset
    ].iloc[0]

    ax.axvline(
        best["C"],
        linestyle="--",
        color="red",
        label=f"Secilen C={best['C']}"
    )

    ax.axhline(
        best["baseline_macro_f1"],
        linestyle=":",
        color="gray",
        label="Temel model"
    )

    ax.set_xscale("log")

    ax.set_title(
        ML_ASSET_NAMES[asset]
    )

    ax.set_xlabel("C")
    ax.set_ylabel("Macro F1")
    ax.legend(fontsize=8)

fig.suptitle(
    "BorsaIQ - Logistic Regression Optimizasyonu",
    fontsize=17
)

plt.tight_layout()

plt.savefig(
    ML_REPORT_DIR /
    "logistic_optimization.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ============================================================
# 7. CONFUSION MATRIX GRAFIKLERI
# ============================================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for ax, asset in zip(
    axes.flat,
    ML_ASSETS
):

    sns.heatmap(
        logistic_confusion_matrices[asset],
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=[
            "Dusus",
            "Sabit",
            "Yukselis"
        ],
        yticklabels=[
            "Dusus",
            "Sabit",
            "Yukselis"
        ],
        ax=ax
    )

    ax.set_title(
        ML_ASSET_NAMES[asset]
    )

    ax.set_xlabel("Tahmin edilen sinif")
    ax.set_ylabel("Gercek sinif")

fig.suptitle(
    "BorsaIQ - Logistic Regression Confusion Matrix",
    fontsize=17
)

plt.tight_layout()

plt.savefig(
    ML_REPORT_DIR /
    "logistic_confusion_matrices.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ============================================================
# 8. TEMEL MODEL KARSILASTIRMASI
# ============================================================

comparison_plot = logistic_results_df.set_index(
    "asset"
)[[
    "validation_macro_f1",
    "baseline_macro_f1"
]]

comparison_plot.columns = [
    "Logistic Regression",
    "Temel Model"
]

ax = comparison_plot.plot(
    kind="bar",
    figsize=(13, 6),
    color=["seagreen", "steelblue"]
)

ax.set_title(
    "Logistic Regression - Temel Model Karsilastirmasi"
)

ax.set_ylabel("Macro F1")
ax.set_xlabel("Varlik")
ax.set_ylim(0, 1)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    ML_REPORT_DIR /
    "logistic_baseline_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ============================================================
# 9. SINIF BAZINDA F1 SKORLARI
# ============================================================

class_pivot = logistic_class_report_df.pivot(
    index="asset",
    columns="class_name",
    values="f1-score"
)

class_pivot = class_pivot.reindex(
    index=ML_ASSETS,
    columns=[
        "Dusus",
        "Sabit",
        "Yukselis"
    ]
)

plt.figure(figsize=(10, 6))

sns.heatmap(
    class_pivot,
    annot=True,
    fmt=".4f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1
)

plt.title(
    "Logistic Regression - Sinif Bazinda F1"
)

plt.tight_layout()

plt.savefig(
    ML_REPORT_DIR /
    "logistic_class_f1.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ============================================================
# 10. KATSAYI ANALIZI
# ============================================================

coefficient_summary = (
    logistic_coefficients_df
    .groupby("feature")[
        "absolute_coefficient"
    ]
    .mean()
    .sort_values(ascending=True)
)

plt.figure(figsize=(11, 6))

coefficient_summary.plot(
    kind="barh",
    color="steelblue"
)

plt.title(
    "Logistic Regression - Ortalama Mutlak Katsayilar"
)

plt.xlabel("Ortalama mutlak katsayi")
plt.ylabel("Ozellik")

plt.tight_layout()

plt.savefig(
    ML_REPORT_DIR /
    "logistic_feature_coefficients.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ============================================================
# 11. RAPORLARIN KAYDEDILMESI
# ============================================================

logistic_reports = {

    "logistic_model_results.csv":
        logistic_results_df,

    "logistic_optimization_results.csv":
        logistic_optimization_df,

    "logistic_validation_predictions.csv":
        logistic_predictions_df,

    "logistic_feature_coefficients.csv":
        logistic_coefficients_df,

    "logistic_classification_report.csv":
        logistic_class_report_df
}

for filename, dataframe in logistic_reports.items():

    dataframe.to_csv(
        ML_REPORT_DIR / filename,
        index=False
    )

    print("Kaydedildi:", filename)

# ============================================================
# 12. GENEL OZET
# ============================================================

mean_accuracy = logistic_results_df[
    "validation_accuracy"
].mean()

mean_balanced_accuracy = logistic_results_df[
    "validation_balanced_accuracy"
].mean()

mean_macro_f1 = logistic_results_df[
    "validation_macro_f1"
].mean()

baseline_wins = (
    logistic_results_df[
        "validation_macro_f1"
    ]
    >
    logistic_results_df[
        "baseline_macro_f1"
    ]
).sum()

balanced_selected = (
    logistic_results_df["class_weight"]
    == "balanced"
).sum()

print("\n" + "=" * 65)
print("BORSAIQ - ASAMA 8.1 GENEL OZETI")
print("=" * 65)

print(
    "Secilen model:",
    len(logistic_models)
)

print(
    "Denenen konfigurasyon:",
    len(logistic_optimization_df)
)

print(
    "Toplam egitim kaydi:",
    logistic_results_df["train_samples"].sum()
)

print(
    "Toplam dogrulama kaydi:",
    logistic_results_df[
        "validation_samples"
    ].sum()
)

print(
    "Ortalama Accuracy (%):",
    round(mean_accuracy * 100, 4)
)

print(
    "Ortalama Balanced Accuracy (%):",
    round(mean_balanced_accuracy * 100, 4)
)

print(
    "Ortalama Macro F1:",
    round(mean_macro_f1, 4)
)

print(
    "Macro F1 ile temel modeli gecen:",
    baseline_wins,
    "/ 6"
)

print(
    "Balanced agirlik secilen model:",
    balanced_selected,
    "/ 6"
)

print(
    "Onceki KNN ortalama Macro F1:",
    0.3761
)

print(
    "KNN ile Macro F1 farki:",
    round(mean_macro_f1 - 0.3761, 4)
)

print(
    "Toplam islem suresi (saniye):",
    round(time.time() - start_time, 2)
)

print("Olusturulan CSV: 5")
print("Olusturulan grafik: 5")
print("Test verisi: Kullanilmadi")
print("Rapor klasoru:", ML_REPORT_DIR)

print("\nTum kontroller: BASARILI")
print("ASAMA 8.1 - LOGISTIC REGRESSION TAMAMLANDI.")
