# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 60
# ================================================================
# BORSAIQ - ASAMA 8.3
# XGBOOST CLASSIFIER
# ================================================================

import time
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from IPython.display import display

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.utils.class_weight import compute_sample_weight

stage_start = time.perf_counter()

print("=" * 65)
print("BORSAIQ - ASAMA 8.3")
print("XGBOOST CLASSIFIER")
print("=" * 65)

# ================================================================
# 1. AYARLAR
# ================================================================

XGB_REPORT_DIR = Path(
    "/content/drive/MyDrive/BorsaIQ/reports/machine_learning"
)

XGB_REPORT_DIR.mkdir(parents=True, exist_ok=True)

XGB_ASSETS = [
    "brent",
    "eur_try",
    "gold",
    "silver",
    "usd_try",
    "wti"
]

XGB_ASSET_NAMES = {
    "brent": "Brent Petrol",
    "eur_try": "Euro/TL",
    "gold": "Altin",
    "silver": "Gumus",
    "usd_try": "Dolar/TL",
    "wti": "WTI Petrol"
}

XGB_FEATURES = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

XGB_CLASSES = [0, 1, 2]

XGB_CLASS_NAMES = [
    "Dusus",
    "Sabit",
    "Yukselis"
]

XGB_ESTIMATORS = [100, 200, 300]
XGB_DEPTHS = [2, 4, 6]
XGB_LEARNING_RATES = [0.03, 0.1]
XGB_WEIGHT_TYPES = ["none", "balanced"]

XGB_RANDOM_STATE = 42

xgb_configs = list(itertools.product(
    XGB_ESTIMATORS,
    XGB_DEPTHS,
    XGB_LEARNING_RATES,
    XGB_WEIGHT_TYPES
))

print("\nVarlik sayisi:", len(XGB_ASSETS))
print("Ozellik sayisi:", len(XGB_FEATURES))
print("Agac sayilari:", XGB_ESTIMATORS)
print("Maksimum derinlikler:", XGB_DEPTHS)
print("Ogrenme oranlari:", XGB_LEARNING_RATES)
print("Ornek agirliklari:", XGB_WEIGHT_TYPES)

print(
    "Varlik basina konfigurasyon:",
    len(xgb_configs)
)

print(
    "Toplam konfigurasyon:",
    len(xgb_configs) * len(XGB_ASSETS)
)

# ================================================================
# 2. MEVCUT VERI BOLUMLERINI KONTROL ET
# ================================================================

assert "train_data" in globals(), (
    "train_data bulunamadi."
)

assert "validation_data" in globals(), (
    "validation_data bulunamadi."
)

xgb_train_data = train_data.copy()
xgb_validation_data = validation_data.copy()

xgb_target_candidates = [
    "target_direction_1",
    "target_direction_1d",
    "target_direction_1day",
    "direction_1",
    "direction_1d",
    "target_direction"
]

XGB_TARGET = next(
    (
        col for col in xgb_target_candidates
        if col in xgb_train_data.columns
        and col in xgb_validation_data.columns
    ),
    None
)

assert XGB_TARGET is not None, (
    "Hedef sutunu bulunamadi. Mevcut sutunlar: "
    + str(xgb_train_data.columns.tolist())
)

xgb_required_columns = (
    ["date", "asset", XGB_TARGET]
    + XGB_FEATURES
)

for dataset_name, dataset in [
    ("Train", xgb_train_data),
    ("Validation", xgb_validation_data)
]:

    missing_columns = [
        col for col in xgb_required_columns
        if col not in dataset.columns
    ]

    assert not missing_columns, (
        f"{dataset_name} eksik sutunlar: "
        f"{missing_columns}"
    )

    assert not dataset.duplicated(
        ["asset", "date"]
    ).any(), f"{dataset_name}: Tekrarli kayit var."

print("\nHedef sutunu:", XGB_TARGET)
print("Veri sutunlari kontrolu: BASARILI")

# Onceki Random Forest raporunu referans al

xgb_rf_reference = pd.read_csv(
    XGB_REPORT_DIR / "rf_model_results.csv"
).set_index("asset")

xgb_logistic_reference = pd.read_csv(
    XGB_REPORT_DIR / "logistic_model_results.csv"
)

# ================================================================
# 3. SINIF KODLAMA FONKSIYONU
# ================================================================

def xgb_encode_labels(series):

    if pd.api.types.is_numeric_dtype(series):

        unique_values = set(
            series.dropna().unique()
        )

        if unique_values == {-1, 0, 1}:

            encoded = series.map({
                -1: 0,
                0: 1,
                1: 2
            })

        elif unique_values == {0, 1, 2}:

            encoded = series.copy()

        else:

            raise ValueError(
                f"Beklenmeyen sayisal siniflar: "
                f"{unique_values}"
            )

    else:

        normalized = (
            series.astype(str)
            .str.strip()
            .str.lower()
        )

        encoded = normalized.map({
            "dusus": 0,
            "düşüş": 0,
            "down": 0,
            "sabit": 1,
            "flat": 1,
            "yukselis": 2,
            "yükseliş": 2,
            "up": 2
        })

    assert not encoded.isna().any(), (
        "Sinif kodlama hatasi."
    )

    return encoded.to_numpy(dtype=np.int64)


# ================================================================
# 4. METRIK FONKSIYONU
# ================================================================

def xgb_calculate_metrics(y_true, y_pred):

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
            labels=XGB_CLASSES,
            average="macro",
            zero_division=0
        )
    }


# ================================================================
# 5. MODEL VE RAPOR DEPOLARI
# ================================================================

xgb_models = {}
xgb_confusion_matrices = {}
xgb_validation_predictions = {}

xgb_results = []
xgb_optimization_results = []
xgb_prediction_records = []
xgb_feature_importance_records = []
xgb_classification_records = []

# ================================================================
# 6. VARLIK BAZINDA MODEL EGITIMI
# ================================================================

for asset in XGB_ASSETS:

    asset_start = time.perf_counter()

    print("\n" + "=" * 65)
    print(f"{asset.upper()} EGITILIYOR")
    print("=" * 65)

    train_asset = (
        xgb_train_data[
            xgb_train_data["asset"] == asset
        ]
        .dropna(subset=XGB_FEATURES + [XGB_TARGET])
        .sort_values("date")
        .reset_index(drop=True)
    )

    validation_asset = (
        xgb_validation_data[
            xgb_validation_data["asset"] == asset
        ]
        .dropna(subset=XGB_FEATURES + [XGB_TARGET])
        .sort_values("date")
        .reset_index(drop=True)
    )

    assert len(train_asset) > 0
    assert len(validation_asset) > 0

    assert (
        pd.to_datetime(train_asset["date"]).max()
        <
        pd.to_datetime(validation_asset["date"]).min()
    ), "Kronolojik veri bolumu hatasi."

    X_train = train_asset[
        XGB_FEATURES
    ].to_numpy(dtype=np.float32)

    X_validation = validation_asset[
        XGB_FEATURES
    ].to_numpy(dtype=np.float32)

    y_train = xgb_encode_labels(
        train_asset[XGB_TARGET]
    )

    y_validation = xgb_encode_labels(
        validation_asset[XGB_TARGET]
    )

    assert np.isfinite(X_train).all()
    assert np.isfinite(X_validation).all()

    assert set(np.unique(y_train)) == {0, 1, 2}
    assert set(np.unique(y_validation)) == {0, 1, 2}

    # Onceki algoritmalarla ayni kayit sayilari

    reference = xgb_rf_reference.loc[asset]

    assert len(X_train) == int(
        reference["train_samples"]
    ), f"{asset}: Egitim kaydi uyumsuz."

    assert len(X_validation) == int(
        reference["validation_samples"]
    ), f"{asset}: Dogrulama kaydi uyumsuz."

    print("Egitim kaydi:", len(X_train))
    print("Dogrulama kaydi:", len(X_validation))

    # ------------------------------------------------------------
    # Temel model
    # ------------------------------------------------------------

    majority_class = int(
        np.bincount(y_train).argmax()
    )

    baseline_predictions = np.full(
        len(y_validation),
        majority_class,
        dtype=np.int64
    )

    baseline_metrics = xgb_calculate_metrics(
        y_validation,
        baseline_predictions
    )

    baseline_accuracy = baseline_metrics[
        "validation_accuracy"
    ]

    baseline_balanced_accuracy = baseline_metrics[
        "validation_balanced_accuracy"
    ]

    baseline_macro_f1 = baseline_metrics[
        "validation_macro_f1"
    ]

    assert np.isclose(
        baseline_macro_f1,
        reference["baseline_macro_f1"],
        atol=0.0001
    ), f"{asset}: Temel model F1 uyumsuz."

    assert np.isclose(
        baseline_accuracy,
        reference["baseline_accuracy"],
        atol=0.0001
    ), f"{asset}: Temel model Accuracy uyumsuz."

    # Agirliklar yalnizca egitim verisinden

    balanced_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    best_model = None
    best_record = None
    best_score = None

    # ------------------------------------------------------------
    # Hiperparametre optimizasyonu
    # ------------------------------------------------------------

    for config_index, config in enumerate(
        xgb_configs,
        start=1
    ):

        (
            n_estimators,
            max_depth,
            learning_rate,
            weight_type
        ) = config

        model = XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=XGB_RANDOM_STATE,
            n_jobs=2,
            verbosity=0
        )

        sample_weights = (
            balanced_weights
            if weight_type == "balanced"
            else None
        )

        training_start = time.perf_counter()

        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights
        )

        training_seconds = (
            time.perf_counter() - training_start
        )

        predictions = model.predict(
            X_validation
        )

        metrics = xgb_calculate_metrics(
            y_validation,
            predictions
        )

        record = {
            "asset": asset,
            "algorithm": "XGBoost",
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "sample_weight": weight_type,
            **metrics,
            "training_seconds": training_seconds
        }

        xgb_optimization_results.append(
            record.copy()
        )

        # Once Macro F1, sonra Balanced Accuracy.
        # Esitlikte daha basit model tercih edilir.

        score = (
            metrics["validation_macro_f1"],
            metrics["validation_balanced_accuracy"],
            metrics["validation_accuracy"],
            -max_depth,
            -n_estimators
        )

        if best_score is None or score > best_score:

            best_score = score
            best_model = model
            best_record = record.copy()

        if (
            config_index % 6 == 0
            or config_index == len(xgb_configs)
        ):

            print(
                f"Konfigurasyon: "
                f"{config_index}/{len(xgb_configs)}"
                f" | En iyi Macro F1: "
                f"{best_score[0]:.4f}"
            )

    # ------------------------------------------------------------
    # Secilen modelin dogrulanmasi
    # ------------------------------------------------------------

    assert best_model is not None

    best_predictions = best_model.predict(
        X_validation
    )

    best_probabilities = best_model.predict_proba(
        X_validation
    )

    assert best_probabilities.shape == (
        len(X_validation), 3
    )

    assert np.isfinite(
        best_probabilities
    ).all()

    assert np.allclose(
        best_probabilities.sum(axis=1),
        1.0,
        atol=1e-5
    )

    assert np.array_equal(
        best_model.classes_,
        np.array(XGB_CLASSES)
    )

    assert np.array_equal(
        best_predictions,
        best_probabilities.argmax(axis=1)
    )

    final_metrics = xgb_calculate_metrics(
        y_validation,
        best_predictions
    )

    assert np.isclose(
        final_metrics["validation_macro_f1"],
        best_record["validation_macro_f1"]
    )

    xgb_models[asset] = best_model

    # ------------------------------------------------------------
    # Confusion matrix
    # ------------------------------------------------------------

    cm = confusion_matrix(
        y_validation,
        best_predictions,
        labels=XGB_CLASSES
    )

    assert cm.sum() == len(y_validation)

    xgb_confusion_matrices[asset] = cm

    # ------------------------------------------------------------
    # Tahmin kayitlari
    # ------------------------------------------------------------

    prediction_df = pd.DataFrame({
        "date": validation_asset["date"],
        "asset": asset,
        "actual": [
            XGB_CLASS_NAMES[int(v)]
            for v in y_validation
        ],
        "predicted": [
            XGB_CLASS_NAMES[int(v)]
            for v in best_predictions
        ],
        "probability_down": best_probabilities[:, 0],
        "probability_flat": best_probabilities[:, 1],
        "probability_up": best_probabilities[:, 2]
    })

    xgb_validation_predictions[asset] = (
        prediction_df.copy()
    )

    xgb_prediction_records.append(
        prediction_df
    )

    # ------------------------------------------------------------
    # Sinif bazinda performans
    # ------------------------------------------------------------

    class_report = classification_report(
        y_validation,
        best_predictions,
        labels=XGB_CLASSES,
        target_names=XGB_CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    for class_name in XGB_CLASS_NAMES:

        xgb_classification_records.append({
            "asset": asset,
            "class_name": class_name,
            **class_report[class_name]
        })

    # ------------------------------------------------------------
    # Ozellik onemleri
    # ------------------------------------------------------------

    feature_importances = (
        best_model.feature_importances_
    )

    assert len(feature_importances) == len(
        XGB_FEATURES
    )

    for feature, importance in zip(
        XGB_FEATURES,
        feature_importances
    ):

        xgb_feature_importance_records.append({
            "asset": asset,
            "feature": feature,
            "importance": float(importance)
        })

    # ------------------------------------------------------------
    # Nihai sonuc
    # ------------------------------------------------------------

    best_record.update({
        "train_samples": len(X_train),

        "validation_samples": len(X_validation),

        "baseline_accuracy":
            baseline_accuracy,

        "baseline_balanced_accuracy":
            baseline_balanced_accuracy,

        "baseline_macro_f1":
            baseline_macro_f1,

        "accuracy_gain_pp": (
            best_record["validation_accuracy"]
            - baseline_accuracy
        ) * 100,

        "macro_f1_gain": (
            best_record["validation_macro_f1"]
            - baseline_macro_f1
        ),

        "total_seconds": (
            time.perf_counter() - asset_start
        )
    })

    xgb_results.append(best_record)

    print("\nEn iyi parametreler:")

    print(
        "Agac sayisi:",
        best_record["n_estimators"]
    )

    print(
        "Maksimum derinlik:",
        best_record["max_depth"]
    )

    print(
        "Ogrenme orani:",
        best_record["learning_rate"]
    )

    print(
        "Ornek agirligi:",
        best_record["sample_weight"]
    )

    print(
        "Accuracy:",
        round(
            best_record["validation_accuracy"], 4
        )
    )

    print(
        "Balanced Accuracy:",
        round(
            best_record[
                "validation_balanced_accuracy"
            ], 4
        )
    )

    print(
        "Macro F1:",
        round(
            best_record["validation_macro_f1"], 4
        )
    )

    print(
        "Temel model Macro F1:",
        round(baseline_macro_f1, 4)
    )

    print("Model kontrolu: BASARILI")


# ================================================================
# 7. SONUC TABLOLARI
# ================================================================

xgb_results_df = pd.DataFrame(
    xgb_results
)

xgb_optimization_df = pd.DataFrame(
    xgb_optimization_results
)

xgb_predictions_df = pd.concat(
    xgb_prediction_records,
    ignore_index=True
)

xgb_feature_importance_df = pd.DataFrame(
    xgb_feature_importance_records
)

xgb_classification_df = pd.DataFrame(
    xgb_classification_records
)

assert len(xgb_results_df) == 6
assert len(xgb_models) == 6
assert len(xgb_optimization_df) == 216
assert len(xgb_feature_importance_df) == 48
assert len(xgb_classification_df) == 18

assert len(xgb_predictions_df) == (
    xgb_results_df["validation_samples"].sum()
)

print("\nXGBOOST SONUCLARI")
display(xgb_results_df.round(4))

print("\nPARAMETRE OPTIMIZASYON SONUCLARI")
display(xgb_optimization_df.round(4))

print("\nSINIF BAZINDA PERFORMANS")
display(xgb_classification_df.round(4))

# ================================================================
# 8. GRAFIK AYARLARI
# ================================================================

sns.set_theme(style="whitegrid")

xgb_graph_count = 0

def xgb_save_figure(fig, filename):

    global xgb_graph_count

    fig.savefig(
        XGB_REPORT_DIR / filename,
        dpi=180,
        bbox_inches="tight",
        facecolor="white"
    )

    xgb_graph_count += 1

    plt.show()
    plt.close(fig)


# ================================================================
# 9. OPTIMIZASYON GRAFIGI
# ================================================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(19, 11)
)

for ax, asset in zip(
    axes.flatten(),
    XGB_ASSETS
):

    asset_opt = xgb_optimization_df[
        xgb_optimization_df["asset"] == asset
    ]

    pivot = asset_opt.pivot_table(
        index="max_depth",
        columns="n_estimators",
        values="validation_macro_f1",
        aggfunc="max"
    )

    sns.heatmap(
        pivot,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        ax=ax
    )

    ax.set_title(
        XGB_ASSET_NAMES[asset]
    )

    ax.set_xlabel("Agac sayisi")
    ax.set_ylabel("Maksimum derinlik")

fig.suptitle(
    "BorsaIQ - XGBoost Optimizasyonu",
    fontsize=18
)

fig.tight_layout()

xgb_save_figure(
    fig,
    "xgb_optimization_heatmap.png"
)

# ================================================================
# 10. CONFUSION MATRIX GRAFIGI
# ================================================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(19, 11)
)

for ax, asset in zip(
    axes.flatten(),
    XGB_ASSETS
):

    sns.heatmap(
        xgb_confusion_matrices[asset],
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=XGB_CLASS_NAMES,
        yticklabels=XGB_CLASS_NAMES,
        ax=ax
    )

    ax.set_title(
        XGB_ASSET_NAMES[asset]
    )

    ax.set_xlabel(
        "Tahmin edilen sinif"
    )

    ax.set_ylabel(
        "Gercek sinif"
    )

fig.suptitle(
    "BorsaIQ - XGBoost Confusion Matrix",
    fontsize=18
)

fig.tight_layout()

xgb_save_figure(
    fig,
    "xgb_confusion_matrices.png"
)

# ================================================================
# 11. TEMEL MODEL KARSILASTIRMASI
# ================================================================

fig, ax = plt.subplots(
    figsize=(14, 6)
)

x = np.arange(len(XGB_ASSETS))
width = 0.35

ax.bar(
    x - width / 2,
    xgb_results_df["validation_macro_f1"],
    width,
    label="XGBoost",
    color="seagreen"
)

ax.bar(
    x + width / 2,
    xgb_results_df["baseline_macro_f1"],
    width,
    label="Temel Model",
    color="steelblue"
)

ax.set_xticks(x)

ax.set_xticklabels([
    XGB_ASSET_NAMES[asset]
    for asset in XGB_ASSETS
])

ax.set_ylim(0, 1)

ax.set_ylabel("Macro F1")

ax.set_title(
    "XGBoost - Temel Model Karsilastirmasi"
)

ax.legend()

fig.tight_layout()

xgb_save_figure(
    fig,
    "xgb_baseline_comparison.png"
)

# ================================================================
# 12. SINIF BAZINDA F1 GRAFIGI
# ================================================================

class_f1_pivot = (
    xgb_classification_df.pivot(
        index="asset",
        columns="class_name",
        values="f1-score"
    )
    .reindex(
        index=XGB_ASSETS,
        columns=XGB_CLASS_NAMES
    )
)

fig, ax = plt.subplots(
    figsize=(11, 7)
)

sns.heatmap(
    class_f1_pivot,
    annot=True,
    fmt=".4f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1,
    ax=ax
)

ax.set_title(
    "XGBoost - Sinif Bazinda F1"
)

fig.tight_layout()

xgb_save_figure(
    fig,
    "xgb_class_f1_heatmap.png"
)

# ================================================================
# 13. ORTALAMA OZELLIK ONEMLERI
# ================================================================

xgb_mean_importance = (
    xgb_feature_importance_df
    .groupby("feature")["importance"]
    .mean()
    .sort_values(ascending=True)
)

fig, ax = plt.subplots(
    figsize=(12, 7)
)

xgb_mean_importance.plot(
    kind="barh",
    color="steelblue",
    ax=ax
)

ax.set_title(
    "XGBoost - Ortalama Ozellik Onemleri"
)

ax.set_xlabel("Ortalama onem")
ax.set_ylabel("Ozellik")

fig.tight_layout()

xgb_save_figure(
    fig,
    "xgb_mean_feature_importance.png"
)

# ================================================================
# 14. VARLIK BAZINDA OZELLIK ONEMLERI
# ================================================================

importance_pivot = (
    xgb_feature_importance_df.pivot(
        index="feature",
        columns="asset",
        values="importance"
    )
    .reindex(columns=XGB_ASSETS)
)

fig, ax = plt.subplots(
    figsize=(13, 8)
)

sns.heatmap(
    importance_pivot,
    annot=True,
    fmt=".4f",
    cmap="Blues",
    ax=ax
)

ax.set_title(
    "XGBoost - Varlik Bazinda Ozellik Onemleri"
)

fig.tight_layout()

xgb_save_figure(
    fig,
    "xgb_asset_feature_importance.png"
)

# ================================================================
# 15. ONCEKI MODELLERLE KARSILASTIRMA
# ================================================================

xgb_mean_f1 = (
    xgb_results_df[
        "validation_macro_f1"
    ].mean()
)

rf_mean_f1 = (
    xgb_rf_reference[
        "validation_macro_f1"
    ].mean()
)

logistic_mean_f1 = (
    xgb_logistic_reference[
        "validation_macro_f1"
    ].mean()
)

# Asama 7.3 / 7.6 dogrulanmis rapor degeri
knn_mean_f1 = 0.3761

xgb_comparison_df = pd.DataFrame({
    "algorithm": [
        "KNN",
        "Random Forest",
        "Logistic Regression",
        "XGBoost"
    ],

    "mean_macro_f1": [
        knn_mean_f1,
        rf_mean_f1,
        logistic_mean_f1,
        xgb_mean_f1
    ]
}).sort_values(
    "mean_macro_f1",
    ascending=False
).reset_index(drop=True)

xgb_comparison_df.insert(
    0,
    "rank",
    np.arange(1, 5)
)

print("\nALGORITMA KARSILASTIRMASI")
display(xgb_comparison_df.round(4))

fig, ax = plt.subplots(
    figsize=(12, 6)
)

plot_df = xgb_comparison_df.sort_values(
    "mean_macro_f1",
    ascending=True
)

colors = [
    "seagreen" if algorithm == "XGBoost"
    else "steelblue"
    for algorithm in plot_df["algorithm"]
]

bars = ax.barh(
    plot_df["algorithm"],
    plot_df["mean_macro_f1"],
    color=colors
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=5
)

ax.set_xlim(0, 1)

ax.set_xlabel("Ortalama Macro F1")

ax.set_title(
    "BorsaIQ - Makine Ogrenmesi Model Karsilastirmasi"
)

fig.tight_layout()

xgb_save_figure(
    fig,
    "xgb_algorithm_comparison.png"
)

# ================================================================
# 16. RAPORLARI KAYDET
# ================================================================

xgb_csv_reports = {
    "xgb_model_results.csv":
        xgb_results_df,

    "xgb_optimization_results.csv":
        xgb_optimization_df,

    "xgb_validation_predictions.csv":
        xgb_predictions_df,

    "xgb_feature_importance.csv":
        xgb_feature_importance_df,

    "xgb_classification_report.csv":
        xgb_classification_df,

    "xgb_algorithm_comparison.csv":
        xgb_comparison_df
}

print()

for filename, dataframe in xgb_csv_reports.items():

    output_path = (
        XGB_REPORT_DIR / filename
    )

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    print("Kaydedildi:", filename)

# ================================================================
# 17. NIHAI KONTROLLER
# ================================================================

assert len(xgb_results_df) == 6

assert len(xgb_optimization_df) == 216

assert xgb_results_df[
    "validation_macro_f1"
].between(0, 1).all()

assert xgb_results_df[
    "validation_accuracy"
].between(0, 1).all()

assert xgb_results_df[
    "validation_balanced_accuracy"
].between(0, 1).all()

assert len(xgb_csv_reports) == 6
assert xgb_graph_count == 7

xgb_baseline_f1_wins = int(
    (
        xgb_results_df["validation_macro_f1"]
        >
        xgb_results_df["baseline_macro_f1"]
    ).sum()
)

xgb_baseline_accuracy_wins = int(
    (
        xgb_results_df["validation_accuracy"]
        >
        xgb_results_df["baseline_accuracy"]
    ).sum()
)

xgb_balanced_count = int(
    (
        xgb_results_df["sample_weight"]
        == "balanced"
    ).sum()
)

xgb_flat_success = int(
    (
        (
            xgb_classification_df["class_name"]
            == "Sabit"
        )
        &
        (
            xgb_classification_df["f1-score"] > 0
        )
    ).sum()
)

xgb_total_seconds = (
    time.perf_counter() - stage_start
)

# ================================================================
# 18. GENEL OZET
# ================================================================

print("\n" + "=" * 65)
print("BORSAIQ - ASAMA 8.3 GENEL OZETI")
print("=" * 65)

print(
    "Secilen model:",
    len(xgb_results_df)
)

print(
    "Denenen konfigurasyon:",
    len(xgb_optimization_df)
)

print(
    "Toplam egitim kaydi:",
    xgb_results_df["train_samples"].sum()
)

print(
    "Toplam dogrulama kaydi:",
    xgb_results_df["validation_samples"].sum()
)

print(
    "Ortalama Accuracy (%):",
    round(
        xgb_results_df[
            "validation_accuracy"
        ].mean() * 100,
        4
    )
)

print(
    "Ortalama Balanced Accuracy (%):",
    round(
        xgb_results_df[
            "validation_balanced_accuracy"
        ].mean() * 100,
        4
    )
)

print(
    "Ortalama Macro F1:",
    round(xgb_mean_f1, 4)
)

print(
    "Macro F1 ile temel modeli gecen:",
    f"{xgb_baseline_f1_wins} / 6"
)

print(
    "Accuracy ile temel modeli gecen:",
    f"{xgb_baseline_accuracy_wins} / 6"
)

print(
    "Balanced agirlik secilen model:",
    f"{xgb_balanced_count} / 6"
)

print(
    "Sabit sinifinda pozitif F1:",
    f"{xgb_flat_success} / 6"
)

print(
    "Onceki KNN Macro F1:",
    round(knn_mean_f1, 4)
)

print(
    "Onceki Random Forest Macro F1:",
    round(rf_mean_f1, 4)
)

print(
    "Onceki Logistic Regression Macro F1:",
    round(logistic_mean_f1, 4)
)

print(
    "KNN ile Macro F1 farki:",
    round(xgb_mean_f1 - knn_mean_f1, 4)
)

print(
    "Random Forest ile Macro F1 farki:",
    round(xgb_mean_f1 - rf_mean_f1, 4)
)

print(
    "Logistic Regression ile Macro F1 farki:",
    round(xgb_mean_f1 - logistic_mean_f1, 4)
)

print(
    "Toplam islem suresi (saniye):",
    round(xgb_total_seconds, 2)
)

print(
    "Olusturulan CSV:",
    len(xgb_csv_reports)
)

print(
    "Olusturulan grafik:",
    xgb_graph_count
)

print("Test verisi: Kullanilmadi")
print("Rapor klasoru:", XGB_REPORT_DIR)

print("\nTum kontroller: BASARILI")
print("ASAMA 8.3 - XGBOOST TAMAMLANDI.")
print("PROJE ILERLEMESI: %75")
print("SIRADAKI: ASAMA 8.4 - MODEL KARSILASTIRMASI")
