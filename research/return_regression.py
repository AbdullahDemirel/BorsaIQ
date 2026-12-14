# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 54
# ============================================================
# BORSAIQ - ASAMA 7.4
# DOGRUSAL REGRESYON VE SAYISAL GETIRI TAHMINI
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from IPython.display import display

REG_REPORT_DIR = Path(
    "/content/drive/MyDrive/BorsaIQ/reports/regression"
)

REG_REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REG_ASSETS = [
    "brent",
    "eur_try",
    "gold",
    "silver",
    "usd_try",
    "wti"
]

REG_ASSET_NAMES = {
    "brent": "Brent Petrol",
    "eur_try": "Euro/TL",
    "gold": "Altin",
    "silver": "Gumus",
    "usd_try": "Dolar/TL",
    "wti": "WTI Petrol"
}

REG_HORIZONS = [1, 5, 20]

REG_FEATURES = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

reg_start_time = time.perf_counter()

print("=" * 65)
print("BORSAIQ - ASAMA 7.4")
print("DOGRUSAL REGRESYON")
print("=" * 65)

print("\nVarlik sayisi:", len(REG_ASSETS))
print("Ozellik sayisi:", len(REG_FEATURES))
print("Tahmin ufuklari:", REG_HORIZONS)
print("Toplam model:", 18)


# ============================================================
# 1. ORIJINAL VERI SETINI HAZIRLA
# ============================================================

reg_source = features.copy()

reg_source["date"] = pd.to_datetime(
    reg_source["date"]
)

reg_source = (
    reg_source
    .sort_values(["asset", "date"])
    .reset_index(drop=True)
)

required_columns = [
    "asset",
    "date",
    "value"
] + REG_FEATURES

assert set(required_columns).issubset(
    reg_source.columns
)

assert reg_source["asset"].nunique() == 6

assert not reg_source.duplicated(
    subset=["asset", "date"]
).any()

# Onceki asamalarda kullanilan veri bolumleri

reg_train_keys = cluster_train[
    ["asset", "date"]
].copy()

reg_validation_keys = cluster_validation[
    ["asset", "date"]
].copy()

reg_train_keys["date"] = pd.to_datetime(
    reg_train_keys["date"]
)

reg_validation_keys["date"] = pd.to_datetime(
    reg_validation_keys["date"]
)

assert not reg_train_keys.duplicated().any()
assert not reg_validation_keys.duplicated().any()

assert len(reg_train_keys) == 24663
assert len(reg_validation_keys) == 5324

assert reg_train_keys.merge(
    reg_validation_keys,
    on=["asset", "date"]
).empty

print("\nOrijinal veri:", reg_source.shape)
print("Egitim kayitlari:", len(reg_train_keys))
print("Dogrulama kayitlari:", len(reg_validation_keys))
print("Veri kontrolu: BASARILI")


# ============================================================
# 2. REGRESYON HEDEF DEGISKENLERINI OLUSTUR
# ============================================================

# Hedef:
# (Gelecekteki fiyat / Mevcut fiyat - 1) * 100
#
# Tahmin ufku takvim gunu degil,
# ilgili varligin gozlem sayisidir.

# Test donemini hedef olusturmadan once disarida birak

reg_validation_ends = (
    reg_validation_keys
    .groupby("asset")["date"]
    .max()
)

reg_source = reg_source[
    reg_source["date"] <=
    reg_source["asset"].map(reg_validation_ends)
].copy()

reg_grouped = reg_source.groupby(
    "asset",
    sort=False
)

for horizon in REG_HORIZONS:

    future_price = reg_grouped["value"].shift(
        -horizon
    )

    future_date = reg_grouped["date"].shift(
        -horizon
    )

    # Negatif veya sifir fiyat iceren
    # tahmin araliklarini disarida birak

    interval_min = (
        reg_source.groupby("asset")["value"]
        .transform(
            lambda s: (
                s.iloc[::-1]
                .rolling(
                    horizon + 1,
                    min_periods=horizon + 1
                )
                .min()
                .iloc[::-1]
            )
        )
    )

    valid_interval = (
        (reg_source["value"] > 0)
        & (future_price > 0)
        & (interval_min > 0)
    )

    reg_source[
        f"reg_future_price_{horizon}"
    ] = future_price

    reg_source[
        f"reg_future_date_{horizon}"
    ] = future_date

    reg_source[
        f"reg_target_{horizon}"
    ] = np.nan

    reg_source.loc[
        valid_interval,
        f"reg_target_{horizon}"
    ] = (
        (
            future_price.loc[valid_interval]
            /
            reg_source.loc[valid_interval, "value"]
        ) - 1
    ) * 100

print("\nREGRESYON HEDEFLERI")

for horizon in REG_HORIZONS:

    column = f"reg_target_{horizon}"

    print(
        f"{horizon} gozlem:",
        reg_source[column].notna().sum(),
        "gecerli hedef"
    )


# ============================================================
# 3. EGITIM VE DOGRULAMA SETLERINI AYIR
# ============================================================

reg_train_all = reg_source.merge(
    reg_train_keys,
    on=["asset", "date"],
    how="inner",
    validate="one_to_one"
)

reg_validation_all = reg_source.merge(
    reg_validation_keys,
    on=["asset", "date"],
    how="inner",
    validate="one_to_one"
)

assert len(reg_train_all) == len(reg_train_keys)
assert len(reg_validation_all) == len(reg_validation_keys)

reg_datasets = {}
reg_split_records = []

for asset in REG_ASSETS:

    asset_train = reg_train_all[
        reg_train_all["asset"] == asset
    ].copy()

    asset_validation = reg_validation_all[
        reg_validation_all["asset"] == asset
    ].copy()

    validation_start = asset_validation["date"].min()
    validation_end = asset_validation["date"].max()

    assert (
        asset_train["date"].max()
        < validation_start
    )

    for horizon in REG_HORIZONS:

        target_column = f"reg_target_{horizon}"
        future_date_column = f"reg_future_date_{horizon}"
        future_price_column = f"reg_future_price_{horizon}"

        # Egitim hedeflerinin dogrulama donemine
        # tasmasini engelle

        tr = asset_train[
            asset_train[future_date_column]
            < validation_start
        ].copy()

        # Dogrulama hedeflerinin test donemine
        # tasmasini engelle

        va = asset_validation[
            asset_validation[future_date_column]
            <= validation_end
        ].copy()

        numeric_columns = (
            REG_FEATURES
            + [
                target_column,
                future_price_column,
                "value"
            ]
        )

        tr = (
            tr.replace([np.inf, -np.inf], np.nan)
            .dropna(subset=numeric_columns)
            .sort_values("date")
            .reset_index(drop=True)
        )

        va = (
            va.replace([np.inf, -np.inf], np.nan)
            .dropna(subset=numeric_columns)
            .sort_values("date")
            .reset_index(drop=True)
        )

        assert len(tr) > 100
        assert len(va) > 100

        assert tr[future_date_column].max() < validation_start

        assert va[future_date_column].max() <= validation_end

        assert np.isfinite(
            tr[REG_FEATURES].to_numpy()
        ).all()

        assert np.isfinite(
            va[REG_FEATURES].to_numpy()
        ).all()

        reg_datasets[(asset, horizon)] = {
            "train": tr,
            "validation": va,
            "target": target_column,
            "future_price": future_price_column,
            "future_date": future_date_column
        }

        reg_split_records.append({
            "asset": asset,
            "horizon": horizon,
            "train_samples": len(tr),
            "validation_samples": len(va),
            "removed_train": len(asset_train) - len(tr),
            "removed_validation": len(asset_validation) - len(va),
            "train_start": tr["date"].min(),
            "train_end": tr["date"].max(),
            "validation_start": va["date"].min(),
            "validation_end": va["date"].max(),
            "last_train_target_date":
                tr[future_date_column].max(),
            "last_validation_target_date":
                va[future_date_column].max()
        })

reg_split_df = pd.DataFrame(
    reg_split_records
)

assert len(reg_datasets) == 18

print("\nREGRESYON VERI BOLUMLERI")

display(reg_split_df)

print("Kronolojik kontrol: BASARILI")
print("Hedef tasmasi kontrolu: BASARILI")
print("Test verisi: Kullanilmadi")


# ============================================================
# 4. REGRESYON PERFORMANS FONKSIYONU
# ============================================================

def calculate_regression_metrics(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    assert len(y_true) == len(y_pred)

    assert np.isfinite(y_true).all()
    assert np.isfinite(y_pred).all()

    return {
        "mae": mean_absolute_error(
            y_true,
            y_pred
        ),

        "rmse": np.sqrt(
            mean_squared_error(
                y_true,
                y_pred
            )
        ),

        "r2": r2_score(
            y_true,
            y_pred
        ),

        "direction_accuracy": np.mean(
            np.sign(y_true) == np.sign(y_pred)
        )
    }


# ============================================================
# 5. LINEAR REGRESSION MODELLERINI EGIT
# ============================================================

linear_models = {}

linear_result_records = []
linear_prediction_records = []
linear_coefficient_records = []

for asset in REG_ASSETS:

    print("\n" + "=" * 65)
    print(asset.upper(), "EGITILIYOR")
    print("=" * 65)

    for horizon in REG_HORIZONS:

        dataset = reg_datasets[
            (asset, horizon)
        ]

        tr = dataset["train"]
        va = dataset["validation"]

        target = dataset["target"]

        X_train = tr[REG_FEATURES]
        X_validation = va[REG_FEATURES]

        y_train = tr[target].to_numpy()
        y_validation = va[target].to_numpy()

        model_start = time.perf_counter()

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression())
        ])

        # Olceklendirme yalnizca egitim
        # verisinden ogrenilir

        model.fit(
            X_train,
            y_train
        )

        train_prediction = model.predict(
            X_train
        )

        validation_prediction = model.predict(
            X_validation
        )

        train_metrics = calculate_regression_metrics(
            y_train,
            train_prediction
        )

        validation_metrics = calculate_regression_metrics(
            y_validation,
            validation_prediction
        )

        # Temel model: gelecekte fiyat degismeyecek

        baseline_prediction = np.zeros(
            len(y_validation)
        )

        baseline_metrics = calculate_regression_metrics(
            y_validation,
            baseline_prediction
        )

        # Ikinci temel model:
        # egitim doneminin ortalama getirisi

        mean_baseline_prediction = np.full(
            len(y_validation),
            y_train.mean()
        )

        mean_baseline_metrics = (
            calculate_regression_metrics(
                y_validation,
                mean_baseline_prediction
            )
        )

        current_prices = va["value"].to_numpy()

        actual_future_prices = va[
            dataset["future_price"]
        ].to_numpy()

        predicted_future_prices = (
            current_prices
            *
            (1 + validation_prediction / 100)
        )

        assert np.allclose(
            current_prices * (1 + y_validation / 100),
            actual_future_prices
        )

        price_metrics = calculate_regression_metrics(
            actual_future_prices,
            predicted_future_prices
        )

        price_baseline_metrics = (
            calculate_regression_metrics(
                actual_future_prices,
                current_prices
            )
        )

        elapsed = (
            time.perf_counter() - model_start
        )

        linear_models[
            (asset, horizon)
        ] = model

        linear_result_records.append({
            "asset": asset,
            "horizon": horizon,
            "algorithm": "Linear Regression",

            "train_samples": len(tr),
            "validation_samples": len(va),

            "train_mae": train_metrics["mae"],
            "train_rmse": train_metrics["rmse"],
            "train_r2": train_metrics["r2"],

            "validation_mae":
                validation_metrics["mae"],

            "validation_rmse":
                validation_metrics["rmse"],

            "validation_r2":
                validation_metrics["r2"],

            "direction_accuracy":
                validation_metrics["direction_accuracy"],

            "baseline_mae":
                baseline_metrics["mae"],

            "baseline_rmse":
                baseline_metrics["rmse"],

            "baseline_r2":
                baseline_metrics["r2"],

            "mean_baseline_mae":
                mean_baseline_metrics["mae"],

            "mean_baseline_rmse":
                mean_baseline_metrics["rmse"],

            "rmse_improvement_pct": (
                1 -
                validation_metrics["rmse"]
                /
                baseline_metrics["rmse"]
            ) * 100,

            "price_mae": price_metrics["mae"],
            "price_rmse": price_metrics["rmse"],
            "price_r2": price_metrics["r2"],

            "price_baseline_mae":
                price_baseline_metrics["mae"],

            "price_baseline_rmse":
                price_baseline_metrics["rmse"],

            "training_seconds": elapsed
        })

        for feature, coefficient in zip(
            REG_FEATURES,
            model.named_steps["regressor"].coef_
        ):

            linear_coefficient_records.append({
                "asset": asset,
                "horizon": horizon,
                "feature": feature,
                "coefficient": coefficient,
                "absolute_coefficient": abs(coefficient)
            })

        prediction_frame = pd.DataFrame({
            "asset": asset,
            "horizon": horizon,
            "date": va["date"].to_numpy(),

            "target_date":
                va[dataset["future_date"]].to_numpy(),

            "current_price": current_prices,

            "actual_return": y_validation,
            "predicted_return": validation_prediction,

            "actual_future_price":
                actual_future_prices,

            "predicted_future_price":
                predicted_future_prices,

            "baseline_return":
                baseline_prediction,

            "baseline_price":
                current_prices
        })

        linear_prediction_records.append(
            prediction_frame
        )

        print(f"\nTahmin ufku: {horizon} gozlem")
        print("Egitim:", len(tr))
        print("Dogrulama:", len(va))

        print(
            "MAE:",
            round(validation_metrics["mae"], 4)
        )

        print(
            "RMSE:",
            round(validation_metrics["rmse"], 4)
        )

        print(
            "R2:",
            round(validation_metrics["r2"], 4)
        )

        print(
            "Temel model RMSE:",
            round(baseline_metrics["rmse"], 4)
        )

        print(
            "Yon dogrulugu (%):",
            round(
                validation_metrics[
                    "direction_accuracy"
                ] * 100,
                2
            )
        )

        print("Model kontrolu: BASARILI")


# ============================================================
# 6. SONUC TABLOLARINI OLUSTUR
# ============================================================

linear_results_df = pd.DataFrame(
    linear_result_records
)

linear_predictions_df = pd.concat(
    linear_prediction_records,
    ignore_index=True
)

linear_coefficients_df = pd.DataFrame(
    linear_coefficient_records
)

linear_results_df["beats_zero_baseline"] = (
    linear_results_df["validation_rmse"]
    <
    linear_results_df["baseline_rmse"]
)

linear_results_df["beats_mean_baseline"] = (
    linear_results_df["validation_rmse"]
    <
    linear_results_df["mean_baseline_rmse"]
)

print("\nDOGRUSAL REGRESYON SONUCLARI")

display(
    linear_results_df.round(4)
)

print("\nTEMEL MODEL KARSILASTIRMASI")

display(
    linear_results_df[
        [
            "asset",
            "horizon",
            "validation_rmse",
            "baseline_rmse",
            "mean_baseline_rmse",
            "rmse_improvement_pct",
            "validation_r2",
            "beats_zero_baseline",
            "beats_mean_baseline"
        ]
    ].round(4)
)


# ============================================================
# 7. TAHMIN UFKU BAZINDA PERFORMANS
# ============================================================

linear_horizon_summary_df = (
    linear_results_df
    .groupby("horizon", as_index=False)
    .agg(
        model_count=("asset", "count"),
        mean_mae=("validation_mae", "mean"),
        mean_rmse=("validation_rmse", "mean"),
        mean_r2=("validation_r2", "mean"),

        mean_direction_accuracy=(
            "direction_accuracy",
            "mean"
        ),

        mean_rmse_improvement_pct=(
            "rmse_improvement_pct",
            "mean"
        ),

        zero_baseline_wins=(
            "beats_zero_baseline",
            "sum"
        ),

        mean_baseline_wins=(
            "beats_mean_baseline",
            "sum"
        )
    )
)

print("\nTAHMIN UFKU BAZINDA SONUCLAR")

display(
    linear_horizon_summary_df.round(4)
)


# ============================================================
# 8. GERCEK VE TAHMIN EDILEN GETIRI GRAFIGI
# ============================================================

fig, axes = plt.subplots(
    3, 2,
    figsize=(17, 13)
)

for ax, asset in zip(
    axes.flatten(),
    REG_ASSETS
):

    plot_data = linear_predictions_df[
        (linear_predictions_df["asset"] == asset)
        &
        (linear_predictions_df["horizon"] == 1)
    ].sort_values("date").tail(150)

    ax.plot(
        plot_data["target_date"],
        plot_data["actual_return"],
        label="Gercek getiri",
        linewidth=1.2,
        alpha=0.75
    )

    ax.plot(
        plot_data["target_date"],
        plot_data["predicted_return"],
        label="Tahmini getiri",
        linewidth=1.3
    )

    ax.axhline(
        0,
        color="gray",
        linestyle="--",
        linewidth=0.8
    )

    ax.set_title(
        REG_ASSET_NAMES[asset]
    )

    ax.set_ylabel("Getiri (%)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

fig.suptitle(
    "BorsaIQ - Gercek ve Tahmin Edilen Getiri (1 Gozlem)",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    REG_REPORT_DIR / "linear_return_predictions.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ============================================================
# 9. GERCEK VE TAHMIN EDILEN FIYAT GRAFIGI
# ============================================================

fig, axes = plt.subplots(
    3, 2,
    figsize=(17, 13)
)

for ax, asset in zip(
    axes.flatten(),
    REG_ASSETS
):

    plot_data = linear_predictions_df[
        (linear_predictions_df["asset"] == asset)
        &
        (linear_predictions_df["horizon"] == 1)
    ].sort_values("date").tail(150)

    ax.plot(
        plot_data["target_date"],
        plot_data["actual_future_price"],
        label="Gercek fiyat",
        linewidth=1.5
    )

    ax.plot(
        plot_data["target_date"],
        plot_data["predicted_future_price"],
        label="Tahmini fiyat",
        linestyle="--",
        linewidth=1.3
    )

    ax.plot(
        plot_data["target_date"],
        plot_data["baseline_price"],
        label="Degismeyen fiyat modeli",
        linestyle=":",
        alpha=0.7
    )

    ax.set_title(
        REG_ASSET_NAMES[asset]
    )

    ax.set_ylabel("Fiyat")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

fig.suptitle(
    "BorsaIQ - Gercek ve Tahmin Edilen Fiyat (1 Gozlem)",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    REG_REPORT_DIR / "linear_price_predictions.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ============================================================
# 10. RMSE IYILESME HEATMAP
# ============================================================

improvement_pivot = linear_results_df.pivot(
    index="asset",
    columns="horizon",
    values="rmse_improvement_pct"
).reindex(
    index=REG_ASSETS,
    columns=REG_HORIZONS
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

sns.heatmap(
    improvement_pivot,
    annot=True,
    fmt=".2f",
    cmap="RdYlGn",
    center=0,
    linewidths=0.5,
    ax=ax
)

ax.set_title(
    "Linear Regression - Temel Modele Gore RMSE Iyilesmesi (%)"
)

ax.set_xlabel("Tahmin ufku")
ax.set_ylabel("Varlik")

plt.tight_layout()

plt.savefig(
    REG_REPORT_DIR / "linear_rmse_improvement.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ============================================================
# 11. R2 PERFORMANS HEATMAP
# ============================================================

r2_pivot = linear_results_df.pivot(
    index="asset",
    columns="horizon",
    values="validation_r2"
).reindex(
    index=REG_ASSETS,
    columns=REG_HORIZONS
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

sns.heatmap(
    r2_pivot,
    annot=True,
    fmt=".4f",
    cmap="RdYlGn",
    center=0,
    linewidths=0.5,
    ax=ax
)

ax.set_title(
    "Linear Regression - Getiri Tahmini R2 Skorlari"
)

ax.set_xlabel("Tahmin ufku")
ax.set_ylabel("Varlik")

plt.tight_layout()

plt.savefig(
    REG_REPORT_DIR / "linear_r2_heatmap.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ============================================================
# 12. OZELLIK KATSAYILARI
# ============================================================

linear_feature_summary_df = (
    linear_coefficients_df
    .groupby(
        ["horizon", "feature"],
        as_index=False
    )
    .agg(
        mean_absolute_coefficient=(
            "absolute_coefficient",
            "mean"
        )
    )
)

coefficient_pivot = (
    linear_feature_summary_df.pivot(
        index="feature",
        columns="horizon",
        values="mean_absolute_coefficient"
    )
)

fig, ax = plt.subplots(
    figsize=(10, 7)
)

sns.heatmap(
    coefficient_pivot,
    annot=True,
    fmt=".4f",
    cmap="Blues",
    ax=ax
)

ax.set_title(
    "Linear Regression - Ortalama Mutlak Ozellik Katsayilari"
)

ax.set_xlabel("Tahmin ufku")
ax.set_ylabel("Teknik ozellik")

plt.tight_layout()

plt.savefig(
    REG_REPORT_DIR / "linear_feature_coefficients.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ============================================================
# 13. RAPORLARI KAYDET
# ============================================================

linear_reports = {
    "regression_data_splits.csv":
        reg_split_df,

    "linear_regression_results.csv":
        linear_results_df,

    "linear_regression_predictions.csv":
        linear_predictions_df,

    "linear_regression_coefficients.csv":
        linear_coefficients_df,

    "linear_horizon_summary.csv":
        linear_horizon_summary_df,

    "linear_feature_summary.csv":
        linear_feature_summary_df
}

for filename, dataframe in linear_reports.items():

    dataframe.to_csv(
        REG_REPORT_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

    print("Kaydedildi:", filename)

linear_graph_files = [
    "linear_return_predictions.png",
    "linear_price_predictions.png",
    "linear_rmse_improvement.png",
    "linear_r2_heatmap.png",
    "linear_feature_coefficients.png"
]

for filename in (
    list(linear_reports.keys())
    + linear_graph_files
):

    assert (
        REG_REPORT_DIR / filename
    ).exists()

    assert (
        REG_REPORT_DIR / filename
    ).stat().st_size > 0


# ============================================================
# 14. FINAL KONTROLLERI
# ============================================================

assert len(linear_models) == 18
assert len(linear_results_df) == 18
assert len(linear_coefficients_df) == 144
assert len(linear_horizon_summary_df) == 3

assert not linear_predictions_df.duplicated(
    subset=["asset", "horizon", "date"]
).any()

assert len(linear_predictions_df) == (
    linear_results_df["validation_samples"].sum()
)

reg_total_seconds = (
    time.perf_counter() - reg_start_time
)

print("\n" + "=" * 65)
print("BORSAIQ - ASAMA 7.4 GENEL OZETI")
print("=" * 65)

print("Algoritma: Linear Regression")
print("Varlik sayisi: 6")
print("Tahmin ufku sayisi: 3")
print("Egitilen model:", len(linear_models))

print(
    "Toplam dogrulama tahmini:",
    len(linear_predictions_df)
)

print(
    "Sifir getiri temel modelini gecen:",
    int(
        linear_results_df[
            "beats_zero_baseline"
        ].sum()
    ),
    "/ 18"
)

print(
    "Ortalama getiri temel modelini gecen:",
    int(
        linear_results_df[
            "beats_mean_baseline"
        ].sum()
    ),
    "/ 18"
)

print(
    "Pozitif getiri R2 degerine sahip model:",
    int(
        (
            linear_results_df["validation_r2"] > 0
        ).sum()
    ),
    "/ 18"
)

print("Olusturulan CSV:", len(linear_reports))
print("Olusturulan grafik:", len(linear_graph_files))

print(
    "Toplam islem suresi (saniye):",
    round(reg_total_seconds, 2)
)

print("Test verisi: Kullanilmadi")
print("Rapor klasoru:", REG_REPORT_DIR)

print("\nTum kontroller: BASARILI")
print("ASAMA 7.4 - DOGRUSAL REGRESYON TAMAMLANDI.")

# %% Cell 55
# ============================================================
# BORSAIQ - ASAMA 7.5
# GELISMIS REGRESYON MODELLERI
# ============================================================

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from IPython.display import display

start_time = time.perf_counter()

REG_REPORT_DIR = Path(
    "/content/drive/MyDrive/BorsaIQ/reports/regression"
)

REG_REPORT_DIR.mkdir(parents=True, exist_ok=True)

ASSETS = [
    "brent", "eur_try", "gold",
    "silver", "usd_try", "wti"
]

HORIZONS = [1, 5, 20]

REG_FEATURES = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

REG_ASSET_NAMES = {
    "brent": "Brent Petrol",
    "eur_try": "Euro/TL",
    "gold": "Altin",
    "silver": "Gumus",
    "usd_try": "Dolar/TL",
    "wti": "WTI Petrol"
}

print("=" * 65)
print("BORSAIQ - ASAMA 7.5")
print("GELISMIS REGRESYON MODELLERI")
print("=" * 65)

# ============================================================
# 1. ONCEKI ASAMA VERILERINI OKU
# ============================================================

linear_results_75 = pd.read_csv(
    REG_REPORT_DIR / "linear_regression_results.csv"
)

reg_splits_75 = pd.read_csv(
    REG_REPORT_DIR / "regression_data_splits.csv"
)

assert len(linear_results_75) == 18
assert len(reg_splits_75) == 18

reg_source_75 = pd.read_csv(
    "/content/drive/MyDrive/BorsaIQ/data/processed/"
    "borsaiq_features.csv",
    parse_dates=["date"]
)

reg_source_75 = (
    reg_source_75
    .sort_values(["asset", "date"])
    .reset_index(drop=True)
)

assert not reg_source_75.duplicated(
    ["asset", "date"]
).any()

assert set(REG_FEATURES).issubset(
    reg_source_75.columns
)

print("\nOnceki regresyon sonuclari: BASARILI")
print("Varlik sayisi:", len(ASSETS))
print("Ozellik sayisi:", len(REG_FEATURES))
print("Tahmin ufuklari:", HORIZONS)
print("Yeni model sayisi: 72")

# ============================================================
# 2. REGRESYON HEDEFLERINI HAZIRLA
# ============================================================

for horizon in HORIZONS:

    future_price = (
        reg_source_75.groupby("asset")["value"]
        .shift(-horizon)
    )

    future_date = (
        reg_source_75.groupby("asset")["date"]
        .shift(-horizon)
    )

    valid_price = reg_source_75["value"].gt(0)

    # Negatif veya sifir fiyat gecislerini disla
    for step in range(1, horizon + 1):
        valid_price &= (
            reg_source_75.groupby("asset")["value"]
            .shift(-step)
            .gt(0)
        )

    reg_source_75[f"reg_price_{horizon}"] = future_price

    reg_source_75[f"reg_date_{horizon}"] = future_date

    reg_source_75[f"reg_return_{horizon}"] = np.where(
        valid_price,
        (
            future_price /
            reg_source_75["value"] - 1
        ) * 100,
        np.nan
    )

# ============================================================
# 3. ONCEKI VERI BOLUMLERINI YENIDEN OLUSTUR
# ============================================================

advanced_datasets = {}

for _, split in reg_splits_75.iterrows():

    asset = split["asset"]
    horizon = int(split["horizon"])

    target_col = f"reg_return_{horizon}"
    price_col = f"reg_price_{horizon}"
    date_col = f"reg_date_{horizon}"

    source = reg_source_75.loc[
        reg_source_75["asset"] == asset
    ].copy()

    train = source.loc[
        source["date"].between(
            pd.Timestamp(split["train_start"]),
            pd.Timestamp(split["train_end"])
        )
        &
        (
            source[date_col] <=
            pd.Timestamp(split["last_train_target_date"])
        )
    ].copy()

    validation = source.loc[
        source["date"].between(
            pd.Timestamp(split["validation_start"]),
            pd.Timestamp(split["validation_end"])
        )
        &
        (
            source[date_col] <=
            pd.Timestamp(split["last_validation_target_date"])
        )
    ].copy()

    numeric_cols = REG_FEATURES + [
        target_col, price_col, "value"
    ]

    train = train.loc[
        np.isfinite(
            train[numeric_cols].to_numpy(dtype=float)
        ).all(axis=1)
    ].copy()

    validation = validation.loc[
        np.isfinite(
            validation[numeric_cols].to_numpy(dtype=float)
        ).all(axis=1)
    ].copy()

    assert len(train) == int(split["train_samples"]), (
        f"{asset}-{horizon}: Egitim kayitlari uyusmuyor. "
        f"Beklenen: {split['train_samples']}, "
        f"Bulunan: {len(train)}"
    )

    assert len(validation) == int(
        split["validation_samples"]
    ), (
        f"{asset}-{horizon}: Dogrulama kayitlari uyusmuyor. "
        f"Beklenen: {split['validation_samples']}, "
        f"Bulunan: {len(validation)}"
    )

    assert (
        train[date_col].max() <
        validation["date"].min()
    )

    advanced_datasets[(asset, horizon)] = (
        train,
        validation
    )

assert len(advanced_datasets) == 18

print("\nVeri bolumleri kontrolu: BASARILI")
print("Kronolojik kontrol: BASARILI")
print("Hedef tasmasi kontrolu: BASARILI")
print("Test verisi: Kullanilmadi")

# ============================================================
# 4. MODEL TANIMLARI
# ============================================================

def create_regression_models():

    return {
        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0))
        ]),

        "Lasso Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso(
                alpha=0.01,
                max_iter=20000,
                tol=1e-5
            ))
        ]),

        "Random Forest Regression": RandomForestRegressor(
            n_estimators=150,
            max_depth=8,
            min_samples_leaf=20,
            max_features=0.8,
            random_state=42,
            n_jobs=-1
        ),

        "KNN Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsRegressor(
                n_neighbors=31,
                weights="distance",
                metric="manhattan",
                n_jobs=-1
            ))
        ])
    }


def calculate_regression_metrics(actual, predicted):

    return {
        "mae": mean_absolute_error(actual, predicted),

        "rmse": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "r2": r2_score(actual, predicted)
    }


advanced_models = {}
advanced_results = []
advanced_predictions = []
advanced_importance = []

# ============================================================
# 5. MODELLERI EGIT
# ============================================================

for asset in ASSETS:

    print("\n" + "=" * 65)
    print(REG_ASSET_NAMES[asset].upper())
    print("=" * 65)

    for horizon in HORIZONS:

        train, validation = advanced_datasets[
            (asset, horizon)
        ]

        target_col = f"reg_return_{horizon}"
        price_col = f"reg_price_{horizon}"
        date_col = f"reg_date_{horizon}"

        X_train = train[REG_FEATURES]
        X_val = validation[REG_FEATURES]

        y_train = train[target_col].to_numpy()
        y_val = validation[target_col].to_numpy()

        current_price = validation["value"].to_numpy()
        actual_price = validation[price_col].to_numpy()

        zero_baseline = np.zeros(len(y_val))

        mean_baseline = np.full(
            len(y_val),
            y_train.mean()
        )

        zero_metrics = calculate_regression_metrics(
            y_val,
            zero_baseline
        )

        mean_metrics = calculate_regression_metrics(
            y_val,
            mean_baseline
        )

        price_baseline_metrics = (
            calculate_regression_metrics(
                actual_price,
                current_price
            )
        )

        previous = linear_results_75.loc[
            (linear_results_75["asset"] == asset)
            &
            (linear_results_75["horizon"] == horizon)
        ].iloc[0]

        # Onceki asamayla ayni hedeflerin kullanildigini
        # temel model metrikleriyle kontrol et
        assert np.isclose(
            zero_metrics["rmse"],
            previous["baseline_rmse"],
            atol=0.0001,
            rtol=0
        ), f"{asset}-{horizon}: Temel model RMSE uyusmuyor"

        assert np.isclose(
            mean_metrics["rmse"],
            previous["mean_baseline_rmse"],
            atol=0.0001,
            rtol=0
        ), f"{asset}-{horizon}: Ortalama temel model uyusmuyor"

        print(
            f"\nTahmin ufku: {horizon} gozlem | "
            f"Egitim: {len(train)} | "
            f"Dogrulama: {len(validation)}"
        )

        for algorithm, model in (
            create_regression_models().items()
        ):

            model_start = time.perf_counter()

            model.fit(X_train, y_train)

            train_pred = model.predict(X_train)
            val_pred = model.predict(X_val)

            assert np.isfinite(val_pred).all()

            train_metrics = calculate_regression_metrics(
                y_train,
                train_pred
            )

            val_metrics = calculate_regression_metrics(
                y_val,
                val_pred
            )

            predicted_price = current_price * (
                1 + val_pred / 100
            )

            price_metrics = calculate_regression_metrics(
                actual_price,
                predicted_price
            )

            direction_accuracy = np.mean(
                np.sign(y_val) == np.sign(val_pred)
            )

            always_up_accuracy = np.mean(y_val > 0)

            always_down_accuracy = np.mean(y_val < 0)

            rmse_improvement = (
                1 -
                val_metrics["rmse"] /
                zero_metrics["rmse"]
            ) * 100

            linear_improvement = (
                1 -
                val_metrics["rmse"] /
                previous["validation_rmse"]
            ) * 100

            elapsed = (
                time.perf_counter() - model_start
            )

            advanced_models[
                (asset, horizon, algorithm)
            ] = model

            advanced_results.append({
                "asset": asset,
                "horizon": horizon,
                "algorithm": algorithm,

                "train_samples": len(train),
                "validation_samples": len(validation),

                "train_mae": train_metrics["mae"],
                "train_rmse": train_metrics["rmse"],
                "train_r2": train_metrics["r2"],

                "validation_mae": val_metrics["mae"],
                "validation_rmse": val_metrics["rmse"],
                "validation_r2": val_metrics["r2"],

                "direction_accuracy": direction_accuracy,
                "always_up_accuracy": always_up_accuracy,
                "always_down_accuracy": always_down_accuracy,

                "baseline_rmse": zero_metrics["rmse"],
                "mean_baseline_rmse": mean_metrics["rmse"],

                "rmse_improvement_pct": rmse_improvement,

                "linear_rmse": previous["validation_rmse"],

                "linear_improvement_pct": linear_improvement,

                "price_mae": price_metrics["mae"],
                "price_rmse": price_metrics["rmse"],
                "price_r2": price_metrics["r2"],

                "price_baseline_mae":
                    price_baseline_metrics["mae"],

                "price_baseline_rmse":
                    price_baseline_metrics["rmse"],

                "beats_zero_baseline":
                    val_metrics["rmse"] <
                    zero_metrics["rmse"],

                "beats_mean_baseline":
                    val_metrics["rmse"] <
                    mean_metrics["rmse"],

                "beats_linear":
                    val_metrics["rmse"] <
                    previous["validation_rmse"],

                "beats_both_direction_baselines":
                    direction_accuracy >
                    max(
                        always_up_accuracy,
                        always_down_accuracy
                    ),

                "training_seconds": elapsed
            })

            advanced_predictions.append(
                pd.DataFrame({
                    "date": validation["date"].to_numpy(),
                    "target_date":
                        validation[date_col].to_numpy(),

                    "asset": asset,
                    "horizon": horizon,
                    "algorithm": algorithm,

                    "actual_return": y_val,
                    "predicted_return": val_pred,

                    "current_price": current_price,
                    "actual_price": actual_price,
                    "predicted_price": predicted_price,

                    "actual_direction": np.sign(y_val),
                    "predicted_direction": np.sign(val_pred)
                })
            )

            # Katsayi ve ozellik onemleri
            if algorithm == "Random Forest Regression":

                for feature, importance in zip(
                    REG_FEATURES,
                    model.feature_importances_
                ):

                    advanced_importance.append({
                        "asset": asset,
                        "horizon": horizon,
                        "algorithm": algorithm,
                        "feature": feature,
                        "importance": importance,
                        "importance_type": "impurity"
                    })

            elif algorithm in [
                "Ridge Regression",
                "Lasso Regression"
            ]:

                coefficients = (
                    model.named_steps["model"].coef_
                )

                for feature, coefficient in zip(
                    REG_FEATURES,
                    coefficients
                ):

                    advanced_importance.append({
                        "asset": asset,
                        "horizon": horizon,
                        "algorithm": algorithm,
                        "feature": feature,
                        "importance": abs(coefficient),
                        "coefficient": coefficient,
                        "importance_type":
                            "absolute_scaled_coefficient"
                    })

            print(
                f"  {algorithm:26s} | "
                f"RMSE: {val_metrics['rmse']:.4f} | "
                f"R2: {val_metrics['r2']:.4f} | "
                f"Yon: {direction_accuracy * 100:.2f}%"
            )

# ============================================================
# 6. SONUCLARI BIRLESTIR
# ============================================================

advanced_results_df = pd.DataFrame(
    advanced_results
)

advanced_predictions_df = pd.concat(
    advanced_predictions,
    ignore_index=True
)

advanced_importance_df = pd.DataFrame(
    advanced_importance
)

assert len(advanced_results_df) == 72
assert len(advanced_models) == 72

assert len(advanced_predictions_df) == (
    advanced_results_df["validation_samples"].sum()
)

assert not advanced_results_df.duplicated(
    ["asset", "horizon", "algorithm"]
).any()

assert not advanced_predictions_df.duplicated(
    ["asset", "horizon", "algorithm", "date"]
).any()

# ============================================================
# 7. ALGORITMA OZETLERI
# ============================================================

advanced_summary_df = (
    advanced_results_df
    .groupby("algorithm")
    .agg(
        model_count=("asset", "size"),

        mean_mae=("validation_mae", "mean"),

        mean_rmse=("validation_rmse", "mean"),

        mean_r2=("validation_r2", "mean"),

        mean_direction_accuracy=(
            "direction_accuracy", "mean"
        ),

        mean_rmse_improvement_pct=(
            "rmse_improvement_pct", "mean"
        ),

        zero_baseline_wins=(
            "beats_zero_baseline", "sum"
        ),

        mean_baseline_wins=(
            "beats_mean_baseline", "sum"
        ),

        linear_wins=("beats_linear", "sum"),

        direction_baseline_wins=(
            "beats_both_direction_baselines", "sum"
        )
    )
    .reset_index()
    .sort_values(
        "mean_rmse_improvement_pct",
        ascending=False
    )
)

advanced_best_df = (
    advanced_results_df
    .sort_values("validation_rmse")
    .groupby(["asset", "horizon"])
    .head(1)
    .sort_values(["asset", "horizon"])
    .reset_index(drop=True)
)

advanced_horizon_df = (
    advanced_results_df
    .groupby(["algorithm", "horizon"])
    .agg(
        model_count=("asset", "size"),
        mean_rmse=("validation_rmse", "mean"),
        mean_r2=("validation_r2", "mean"),
        mean_direction_accuracy=(
            "direction_accuracy", "mean"
        ),
        mean_rmse_improvement_pct=(
            "rmse_improvement_pct", "mean"
        ),
        linear_wins=("beats_linear", "sum")
    )
    .reset_index()
)

print("\nGELISMIS REGRESYON SONUCLARI")

display(
    advanced_results_df.round(4)
)

print("\nALGORITMALARIN GENEL PERFORMANSI")

display(
    advanced_summary_df.round(4)
)

print("\nVARLIK VE TAHMIN UFKU BAZINDA EN IYI MODEL")

display(
    advanced_best_df[[
        "asset",
        "horizon",
        "algorithm",
        "validation_rmse",
        "validation_r2",
        "direction_accuracy",
        "rmse_improvement_pct",
        "linear_improvement_pct",
        "beats_linear"
    ]].round(4)
)

print("\nTAHMIN UFKU BAZINDA SONUCLAR")

display(
    advanced_horizon_df.round(4)
)

# ============================================================
# 8. GRAFIKLER
# ============================================================

sns.set_theme(style="whitegrid")

# Grafik 1: Temel modele gore RMSE iyilesmesi

fig, ax = plt.subplots(figsize=(12, 6))

sns.barplot(
    data=advanced_summary_df,
    x="algorithm",
    y="mean_rmse_improvement_pct",
    hue="algorithm",
    legend=False,
    ax=ax
)

ax.axhline(0, color="black", linestyle="--")

ax.set_title(
    "BorsaIQ - Temel Modele Gore RMSE Iyilesmesi"
)

ax.set_xlabel("Algoritma")
ax.set_ylabel("Ortalama iyilesme (%)")

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f")

plt.xticks(rotation=15)
plt.tight_layout()

fig.savefig(
    REG_REPORT_DIR / "advanced_rmse_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Grafik 2: Varlik bazinda en iyi modelin iyilesmesi

best_pivot = advanced_best_df.pivot(
    index="asset",
    columns="horizon",
    values="rmse_improvement_pct"
)

fig, ax = plt.subplots(figsize=(10, 6))

sns.heatmap(
    best_pivot,
    annot=True,
    fmt=".2f",
    cmap="RdYlGn",
    center=0,
    ax=ax
)

ax.set_title(
    "En Iyi Gelismis Model - RMSE Iyilesmesi (%)"
)

ax.set_xlabel("Tahmin ufku")
ax.set_ylabel("Varlik")

plt.tight_layout()

fig.savefig(
    REG_REPORT_DIR / "advanced_best_model_heatmap.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Grafik 3: Algoritma ve tahmin ufku bazinda R2

r2_pivot = advanced_horizon_df.pivot(
    index="algorithm",
    columns="horizon",
    values="mean_r2"
)

fig, ax = plt.subplots(figsize=(10, 5))

sns.heatmap(
    r2_pivot,
    annot=True,
    fmt=".4f",
    cmap="RdYlGn",
    center=0,
    ax=ax
)

ax.set_title("Gelismis Regresyon - Ortalama R2")
ax.set_xlabel("Tahmin ufku")
ax.set_ylabel("Algoritma")

plt.tight_layout()

fig.savefig(
    REG_REPORT_DIR / "advanced_r2_heatmap.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Grafik 4: Yon tahmin basarisi

direction_plot = advanced_horizon_df.copy()

direction_plot["direction_pct"] = (
    direction_plot["mean_direction_accuracy"] * 100
)

fig, ax = plt.subplots(figsize=(12, 6))

sns.barplot(
    data=direction_plot,
    x="horizon",
    y="direction_pct",
    hue="algorithm",
    ax=ax
)

ax.set_ylim(0, 100)

ax.axhline(
    50,
    color="gray",
    linestyle="--"
)

ax.set_title(
    "BorsaIQ - Regresyon Yon Tahmin Dogrulugu"
)

ax.set_xlabel("Tahmin ufku")
ax.set_ylabel("Dogruluk (%)")

plt.tight_layout()

fig.savefig(
    REG_REPORT_DIR / "advanced_direction_accuracy.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Grafik 5: Random Forest ozellik onemleri

rf_importance = (
    advanced_importance_df.loc[
        advanced_importance_df["algorithm"] ==
        "Random Forest Regression"
    ]
    .groupby(["feature", "horizon"])["importance"]
    .mean()
    .unstack()
)

fig, ax = plt.subplots(figsize=(10, 7))

sns.heatmap(
    rf_importance,
    annot=True,
    fmt=".4f",
    cmap="Blues",
    ax=ax
)

ax.set_title(
    "Random Forest - Ortalama Ozellik Onemleri"
)

ax.set_xlabel("Tahmin ufku")
ax.set_ylabel("Ozellik")

plt.tight_layout()

fig.savefig(
    REG_REPORT_DIR / "random_forest_feature_importance.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ============================================================
# 9. RAPORLARI KAYDET
# ============================================================

advanced_reports = {
    "advanced_regression_results.csv":
        advanced_results_df,

    "advanced_regression_predictions.csv":
        advanced_predictions_df,

    "advanced_regression_summary.csv":
        advanced_summary_df,

    "advanced_regression_best_models.csv":
        advanced_best_df,

    "advanced_regression_horizon_summary.csv":
        advanced_horizon_df,

    "advanced_regression_feature_importance.csv":
        advanced_importance_df
}

for filename, dataframe in advanced_reports.items():

    dataframe.to_csv(
        REG_REPORT_DIR / filename,
        index=False
    )

    print("Kaydedildi:", filename)

# ============================================================
# 10. GENEL OZET
# ============================================================

total_elapsed = time.perf_counter() - start_time

print("\n" + "=" * 65)
print("BORSAIQ - ASAMA 7.5 GENEL OZETI")
print("=" * 65)

print("Algoritma sayisi: 4")
print("Varlik sayisi:", len(ASSETS))
print("Tahmin ufku sayisi:", len(HORIZONS))
print("Yeni egitilen model:", len(advanced_models))

print(
    "Toplam regresyon modeli:",
    len(advanced_models) + len(linear_results_75)
)

print(
    "Toplam dogrulama tahmini:",
    len(advanced_predictions_df)
)

print(
    "Sifir getiri temel modelini gecen:",
    advanced_results_df["beats_zero_baseline"].sum(),
    "/ 72"
)

print(
    "Ortalama getiri temel modelini gecen:",
    advanced_results_df["beats_mean_baseline"].sum(),
    "/ 72"
)

print(
    "Linear Regression modelini gecen:",
    advanced_results_df["beats_linear"].sum(),
    "/ 72"
)

print(
    "Pozitif R2 degerine sahip:",
    (advanced_results_df["validation_r2"] > 0).sum(),
    "/ 72"
)

print(
    "Iki sabit yon temel modelini de gecen:",
    advanced_results_df[
        "beats_both_direction_baselines"
    ].sum(),
    "/ 72"
)

print(
    "En iyi gelismis algoritma:",
    advanced_summary_df.iloc[0]["algorithm"]
)

print(
    "Ortalama RMSE iyilesmesi (%):",
    round(
        advanced_summary_df.iloc[0][
            "mean_rmse_improvement_pct"
        ],
        4
    )
)

print("Olusturulan CSV: 6")
print("Olusturulan grafik: 5")

print(
    "Toplam islem suresi (saniye):",
    round(total_elapsed, 2)
)

print("Test verisi: Kullanilmadi")
print("Rapor klasoru:", REG_REPORT_DIR)

print("\nTum kontroller: BASARILI")
print("ASAMA 7.5 - GELISMIS REGRESYON TAMAMLANDI.")

# %% Cell 56
# ============================================================
# BORSAIQ - ASAMA 7.6
# REGRESYON MODELLERININ NIHAI KARSILASTIRMASI
# ============================================================

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from IPython.display import display

start_time = time.perf_counter()

REG_REPORT_DIR = Path(
    "/content/drive/MyDrive/BorsaIQ/reports/regression"
)

ASSETS = [
    "brent", "eur_try", "gold",
    "silver", "usd_try", "wti"
]

HORIZONS = [1, 5, 20]

print("=" * 65)
print("BORSAIQ - ASAMA 7.6")
print("REGRESYON MODELLERININ NIHAI KARSILASTIRMASI")
print("=" * 65)

# ============================================================
# 1. MEVCUT SONUCLARI OKU
# ============================================================

linear_final = pd.read_csv(
    REG_REPORT_DIR / "linear_regression_results.csv"
)

advanced_final = pd.read_csv(
    REG_REPORT_DIR / "advanced_regression_results.csv"
)

split_final = pd.read_csv(
    REG_REPORT_DIR / "regression_data_splits.csv"
)

assert len(linear_final) == 18
assert len(advanced_final) == 72
assert len(split_final) == 18

linear_final["algorithm"] = "Linear Regression"

print("\nLinear Regression modeli:", len(linear_final))
print("Gelismis regresyon modeli:", len(advanced_final))
print("Toplam model: 90")
print("Yeni model egitimi: YOK")

# ============================================================
# 2. ORTAK METRIKLERI HAZIRLA
# ============================================================

common_columns = [
    "asset",
    "horizon",
    "algorithm",
    "train_samples",
    "validation_samples",
    "validation_mae",
    "validation_rmse",
    "validation_r2",
    "direction_accuracy",
    "baseline_rmse",
    "mean_baseline_rmse",
    "price_mae",
    "price_rmse",
    "price_r2",
    "price_baseline_rmse"
]

# Olası sutun adi farklarini kontrol et
aliases = {
    "train_count": "train_samples",
    "validation_count": "validation_samples",
    "val_samples": "validation_samples",
    "val_mae": "validation_mae",
    "val_rmse": "validation_rmse",
    "val_r2": "validation_r2",
    "return_direction_accuracy": "direction_accuracy"
}

for old, new in aliases.items():

    if old in linear_final.columns and new not in linear_final.columns:
        linear_final = linear_final.rename(
            columns={old: new}
        )

    if old in advanced_final.columns and new not in advanced_final.columns:
        advanced_final = advanced_final.rename(
            columns={old: new}
        )

# Zorunlu metrik kontrolu
required_columns = [
    "asset",
    "horizon",
    "algorithm",
    "validation_rmse",
    "validation_r2",
    "baseline_rmse",
    "mean_baseline_rmse"
]

for name, frame in [
    ("Linear", linear_final),
    ("Advanced", advanced_final)
]:

    missing = [
        col for col in required_columns
        if col not in frame.columns
    ]

    assert not missing, (
        f"{name} eksik sutunlar: {missing}"
    )

available_columns = [
    col for col in common_columns
    if col in linear_final.columns
    and col in advanced_final.columns
]

all_regression_results = pd.concat(
    [
        linear_final[available_columns],
        advanced_final[available_columns]
    ],
    ignore_index=True
)

assert len(all_regression_results) == 90

assert not all_regression_results.duplicated(
    ["asset", "horizon", "algorithm"]
).any()

assert set(all_regression_results["asset"]) == set(ASSETS)

assert set(
    all_regression_results["horizon"]
) == set(HORIZONS)

assert all_regression_results["algorithm"].nunique() == 5

assert (
    all_regression_results
    .groupby(["asset", "horizon"])
    .size()
    .eq(5)
    .all()
)

print("\nOrtak metrik kontrolu: BASARILI")
print("Algoritma sayisi: 5")
print("Varlik sayisi: 6")
print("Tahmin ufku sayisi: 3")

# ============================================================
# 3. TEMEL MODEL VE VERI UYUMU
# ============================================================

for (asset, horizon), group in (
    all_regression_results.groupby(["asset", "horizon"])
):

    for col in [
        "baseline_rmse",
        "mean_baseline_rmse"
    ]:

        assert np.isfinite(
            group[col].to_numpy(dtype=float)
        ).all()

        assert np.allclose(
            group[col],
            group[col].iloc[0],
            atol=0.0001,
            rtol=0
        ), f"{asset}-{horizon}: {col} uyusmuyor"

    for col in [
        "train_samples",
        "validation_samples"
    ]:

        if col in group.columns:

            assert group[col].nunique() == 1, (
                f"{asset}-{horizon}: {col} uyusmuyor"
            )

assert (
    all_regression_results["baseline_rmse"] > 0
).all()

assert np.isfinite(
    all_regression_results[
        ["validation_rmse", "validation_r2"]
    ].to_numpy()
).all()

print("Temel model uyumu: BASARILI")
print("Mevcut veri bolumleri kontrolu: BASARILI")

# ============================================================
# 4. KARSILASTIRMA METRIKLERINI HESAPLA
# ============================================================

all_regression_results["rmse_improvement_pct"] = (
    1 -
    all_regression_results["validation_rmse"] /
    all_regression_results["baseline_rmse"]
) * 100

all_regression_results["beats_zero_baseline"] = (
    all_regression_results["validation_rmse"] <
    all_regression_results["baseline_rmse"]
)

all_regression_results["beats_mean_baseline"] = (
    all_regression_results["validation_rmse"] <
    all_regression_results["mean_baseline_rmse"]
)

all_regression_results["beats_both_baselines"] = (
    all_regression_results["beats_zero_baseline"]
    &
    all_regression_results["beats_mean_baseline"]
)

all_regression_results["positive_r2"] = (
    all_regression_results["validation_r2"] > 0
)

if {
    "price_rmse",
    "price_baseline_rmse"
}.issubset(all_regression_results.columns):

    all_regression_results["beats_price_baseline"] = (
        all_regression_results["price_rmse"] <
        all_regression_results["price_baseline_rmse"]
    )

# ============================================================
# 5. ALGORITMALARIN GENEL SIRALAMASI
# ============================================================

summary_metrics = {
    "model_count": ("asset", "size"),

    "mean_rmse": (
        "validation_rmse", "mean"
    ),

    "mean_r2": (
        "validation_r2", "mean"
    ),

    "mean_rmse_improvement_pct": (
        "rmse_improvement_pct", "mean"
    ),

    "zero_baseline_wins": (
        "beats_zero_baseline", "sum"
    ),

    "mean_baseline_wins": (
        "beats_mean_baseline", "sum"
    ),

    "both_baseline_wins": (
        "beats_both_baselines", "sum"
    ),

    "positive_r2_count": (
        "positive_r2", "sum"
    )
}

if "validation_mae" in all_regression_results.columns:

    summary_metrics["mean_mae"] = (
        "validation_mae", "mean"
    )

if "direction_accuracy" in all_regression_results.columns:

    summary_metrics["mean_direction_accuracy"] = (
        "direction_accuracy", "mean"
    )

if "beats_price_baseline" in all_regression_results.columns:

    summary_metrics["price_baseline_wins"] = (
        "beats_price_baseline", "sum"
    )

final_regression_summary = (
    all_regression_results
    .groupby("algorithm")
    .agg(**summary_metrics)
    .reset_index()
    .sort_values(
        "mean_rmse_improvement_pct",
        ascending=False
    )
    .reset_index(drop=True)
)

final_regression_summary.insert(
    0,
    "rank",
    np.arange(
        1,
        len(final_regression_summary) + 1
    )
)

print("\nALGORITMALARIN GENEL SIRALAMASI")

display(
    final_regression_summary.round(4)
)

# ============================================================
# 6. VARLIK VE TAHMIN UFKU BAZINDA EN IYI MODEL
# ============================================================

final_best_regression = (
    all_regression_results
    .sort_values([
        "asset",
        "horizon",
        "validation_rmse",
        "algorithm"
    ])
    .groupby(["asset", "horizon"])
    .head(1)
    .reset_index(drop=True)
)

assert len(final_best_regression) == 18

print("\nVARLIK VE TAHMIN UFKU BAZINDA EN IYI MODEL")

display(
    final_best_regression[[
        "asset",
        "horizon",
        "algorithm",
        "validation_rmse",
        "validation_r2",
        "rmse_improvement_pct",
        "beats_both_baselines"
    ]].round(4)
)

# ============================================================
# 7. TEMEL MODELLER DAHIL NIHAI ADAY SECIMI
# ============================================================

# Temel modeller daha basariliysa
# zorunlu olarak makine ogrenmesi modeli secme.

final_selection_rows = []

for _, row in final_best_regression.iterrows():

    candidates = {
        "Zero Return Baseline": row["baseline_rmse"],

        "Mean Return Baseline": row["mean_baseline_rmse"],

        row["algorithm"]: row["validation_rmse"]
    }

    selected_algorithm = min(
        candidates,
        key=candidates.get
    )

    selected_rmse = candidates[selected_algorithm]

    selected_type = (
        "Baseline"
        if selected_algorithm in [
            "Zero Return Baseline",
            "Mean Return Baseline"
        ]
        else "Machine Learning"
    )

    final_selection_rows.append({

        "asset": row["asset"],

        "horizon": row["horizon"],

        "best_ml_algorithm": row["algorithm"],

        "best_ml_rmse": row["validation_rmse"],

        "zero_baseline_rmse": row["baseline_rmse"],

        "mean_baseline_rmse": row["mean_baseline_rmse"],

        "selected_algorithm": selected_algorithm,

        "selected_type": selected_type,

        "selected_rmse": selected_rmse,

        "selected_improvement_pct": (
            1 - selected_rmse / row["baseline_rmse"]
        ) * 100,

        "ml_beats_both_baselines":
            row["beats_both_baselines"],

        "selection_split": "validation",

        "test_evaluated": False
    })

final_regression_selection = pd.DataFrame(
    final_selection_rows
)

assert len(final_regression_selection) == 18

assert (
    final_regression_selection["selected_rmse"] <=
    final_regression_selection["zero_baseline_rmse"]
).all()

assert (
    final_regression_selection["selected_rmse"] <=
    final_regression_selection["mean_baseline_rmse"]
).all()

print("\nTEMEL MODELLER DAHIL SECILEN ADAYLAR")

display(
    final_regression_selection.round(4)
)

print("\nSECILEN MODEL DAGILIMI")

display(
    final_regression_selection[
        "selected_algorithm"
    ].value_counts().to_frame("count")
)

# ============================================================
# 8. TAHMIN UFKU BAZINDA PERFORMANS
# ============================================================

final_horizon_summary = (
    all_regression_results
    .groupby(["algorithm", "horizon"])
    .agg(**summary_metrics)
    .reset_index()
)

print("\nTAHMIN UFKU BAZINDA PERFORMANS")

display(
    final_horizon_summary.round(4)
)

# ============================================================
# 9. SINIFLANDIRMA SONUCLARINI OKU
# ============================================================

KNN_REPORT_DIR = Path(
    "/content/drive/MyDrive/BorsaIQ/reports/knn"
)

classification_final = pd.read_csv(
    KNN_REPORT_DIR / "all_algorithm_comparison.csv"
)

classification_summary_final = pd.read_csv(
    KNN_REPORT_DIR / "algorithm_summary.csv"
)

classification_best_final = pd.read_csv(
    KNN_REPORT_DIR / "best_algorithm_by_asset.csv"
)

assert len(classification_final) == 30
assert len(classification_summary_final) == 5
assert len(classification_best_final) == 6

print("\nSINIFLANDIRMA ALGORITMALARININ OZETI")

display(
    classification_summary_final.round(4)
)

print("\nVARLIK BAZINDA SINIFLANDIRMA ADAYLARI")

display(
    classification_best_final.round(4)
)

# ============================================================
# 10. ASAMA 7 TOPLU MODEL ENVANTERI
# ============================================================

inventory_rows = []

for algorithm, group in (
    classification_final.groupby("algorithm")
):

    inventory_rows.append({
        "task": "Classification",
        "algorithm": algorithm,
        "model_count": len(group),
        "selection_metric": "Macro F1",
        "evaluation_split": "Validation"
    })

for algorithm, group in (
    all_regression_results.groupby("algorithm")
):

    inventory_rows.append({
        "task": "Regression",
        "algorithm": algorithm,
        "model_count": len(group),
        "selection_metric": "RMSE",
        "evaluation_split": "Validation"
    })

stage7_model_inventory = pd.DataFrame(
    inventory_rows
)

assert stage7_model_inventory["model_count"].sum() == 120

print("\nASAMA 7 MODEL ENVANTERI")

display(stage7_model_inventory)

# ============================================================
# 11. GRAFIKLER
# ============================================================

sns.set_theme(style="whitegrid")

# Grafik 1: Genel regresyon siralamasi

fig, ax = plt.subplots(figsize=(12, 6))

plot_data = final_regression_summary.sort_values(
    "mean_rmse_improvement_pct",
    ascending=True
)

colors = [
    "#2e8b57" if value > 0 else "#c75c5c"
    for value in plot_data["mean_rmse_improvement_pct"]
]

bars = ax.barh(
    plot_data["algorithm"],
    plot_data["mean_rmse_improvement_pct"],
    color=colors
)

ax.axvline(
    0,
    color="black",
    linestyle="--"
)

ax.bar_label(
    bars,
    fmt="%.3f%%",
    padding=4
)

ax.margins(x=0.2)

ax.set_title(
    "BorsaIQ - 5 Regresyon Algoritmasinin Karsilastirmasi"
)

ax.set_xlabel(
    "Sifir getiri temel modeline gore RMSE iyilesmesi (%)"
)

plt.tight_layout()

fig.savefig(
    REG_REPORT_DIR / "final_regression_ranking.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Grafik 2: Temel modelleri gecme sayilari

baseline_plot = final_regression_summary.melt(
    id_vars=["algorithm"],
    value_vars=[
        "zero_baseline_wins",
        "mean_baseline_wins",
        "both_baseline_wins"
    ],
    var_name="baseline",
    value_name="wins"
)

baseline_plot["baseline"] = (
    baseline_plot["baseline"].map({

        "zero_baseline_wins": "Sifir getiri",

        "mean_baseline_wins": "Ortalama getiri",

        "both_baseline_wins": "Her iki temel model"
    })
)

fig, ax = plt.subplots(figsize=(13, 6))

sns.barplot(
    data=baseline_plot,
    x="algorithm",
    y="wins",
    hue="baseline",
    ax=ax
)

ax.set_ylim(0, 19)

ax.axhline(
    18,
    linestyle="--",
    color="gray"
)

ax.set_title(
    "Regresyon Algoritmalarinin Temel Model Basarisi"
)

ax.set_xlabel("Algoritma")
ax.set_ylabel("Basarili model sayisi / 18")

plt.xticks(rotation=15)
plt.tight_layout()

fig.savefig(
    REG_REPORT_DIR / "final_baseline_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Grafik 3: Tahmin ufku bazinda iyilesme

horizon_pivot = final_horizon_summary.pivot(
    index="algorithm",
    columns="horizon",
    values="mean_rmse_improvement_pct"
)

fig, ax = plt.subplots(figsize=(10, 6))

sns.heatmap(
    horizon_pivot,
    annot=True,
    fmt=".3f",
    cmap="RdYlGn",
    center=0,
    ax=ax
)

ax.set_title(
    "Regresyon - Tahmin Ufku Bazinda RMSE Iyilesmesi (%)"
)

ax.set_xlabel("Tahmin ufku")
ax.set_ylabel("Algoritma")

plt.tight_layout()

fig.savefig(
    REG_REPORT_DIR / "final_horizon_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Grafik 4: Secilen modeller ve iyilesmeleri

selection_pivot = final_regression_selection.pivot(
    index="asset",
    columns="horizon",
    values="selected_improvement_pct"
)

selection_names = final_regression_selection.pivot(
    index="asset",
    columns="horizon",
    values="selected_algorithm"
)

short_names = {
    "Linear Regression": "Linear",
    "Ridge Regression": "Ridge",
    "Lasso Regression": "Lasso",
    "Random Forest Regression": "RF",
    "KNN Regression": "KNN",
    "Zero Return Baseline": "Zero Baseline",
    "Mean Return Baseline": "Mean Baseline"
}

annotations = selection_pivot.copy().astype(object)

for asset in selection_pivot.index:

    for horizon in selection_pivot.columns:

        name = selection_names.loc[asset, horizon]

        value = selection_pivot.loc[asset, horizon]

        annotations.loc[asset, horizon] = (
            f"{short_names.get(name, name)}\n"
            f"{value:.2f}%"
        )

fig, ax = plt.subplots(figsize=(12, 7))

sns.heatmap(
    selection_pivot,
    annot=annotations,
    fmt="",
    cmap="YlGn",
    vmin=0,
    linewidths=0.5,
    ax=ax
)

ax.set_title(
    "BorsaIQ - Varlik ve Tahmin Ufku Bazinda Secilen Adaylar"
)

ax.set_xlabel("Tahmin ufku")
ax.set_ylabel("Varlik")

plt.tight_layout()

fig.savefig(
    REG_REPORT_DIR / "final_selected_models_heatmap.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Grafik 5: R2 karsilastirmasi

r2_final_pivot = final_horizon_summary.pivot(
    index="algorithm",
    columns="horizon",
    values="mean_r2"
)

fig, ax = plt.subplots(figsize=(10, 6))

sns.heatmap(
    r2_final_pivot,
    annot=True,
    fmt=".4f",
    cmap="RdYlGn",
    center=0,
    ax=ax
)

ax.set_title(
    "BorsaIQ - Nihai Regresyon R2 Karsilastirmasi"
)

ax.set_xlabel("Tahmin ufku")
ax.set_ylabel("Algoritma")

plt.tight_layout()

fig.savefig(
    REG_REPORT_DIR / "final_regression_r2.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ============================================================
# 12. ASAMA 7 SONUC RAPORUNU HAZIRLA
# ============================================================

best_classifier = (
    classification_summary_final
    .sort_values(
        "mean_macro_f1",
        ascending=False
    )
    .iloc[0]
)

best_regressor = final_regression_summary.iloc[0]

ml_selected_count = int(
    (
        final_regression_selection["selected_type"] ==
        "Machine Learning"
    ).sum()
)

baseline_selected_count = int(
    (
        final_regression_selection["selected_type"] ==
        "Baseline"
    ).sum()
)

stage7_summary = pd.DataFrame([{

    "stage": 7,

    "status": "COMPLETED",

    "classification_algorithms": 5,

    "classification_models": 30,

    "regression_algorithms": 5,

    "regression_models": 90,

    "total_models": 120,

    "asset_count": 6,

    "regression_horizon_count": 3,

    "best_classification_algorithm":
        best_classifier["algorithm"],

    "best_classification_macro_f1":
        best_classifier["mean_macro_f1"],

    "best_regression_algorithm":
        best_regressor["algorithm"],

    "best_regression_rmse_improvement_pct":
        best_regressor["mean_rmse_improvement_pct"],

    "ml_regression_candidates": ml_selected_count,

    "baseline_regression_candidates":
        baseline_selected_count,

    "positive_r2_models": int(
        all_regression_results["positive_r2"].sum()
    ),

    "test_data_used": False,

    "selection_split": "Validation",

    "project_progress_pct": 70
}])

# ============================================================
# 13. RAPORLARI KAYDET
# ============================================================

final_reports = {

    "final_regression_all_models.csv":
        all_regression_results,

    "final_regression_algorithm_summary.csv":
        final_regression_summary,

    "final_regression_best_ml_models.csv":
        final_best_regression,

    "final_regression_selected_candidates.csv":
        final_regression_selection,

    "final_regression_horizon_summary.csv":
        final_horizon_summary,

    "stage7_model_inventory.csv":
        stage7_model_inventory,

    "stage7_completion_summary.csv":
        stage7_summary
}

for filename, dataframe in final_reports.items():

    dataframe.to_csv(
        REG_REPORT_DIR / filename,
        index=False
    )

    print("Kaydedildi:", filename)

# ============================================================
# 14. AKADEMIK SINIRLILIKLAR
# ============================================================

limitations_text = """
BORSAIQ - ASAMA 7 AKADEMIK SINIRLILIKLAR

1. Model secimi dogrulama verisiyle yapilmistir.
2. Nihai test performansi henuz hesaplanmamistir.
3. Siniflandirmada sabit sinifi ciddi bicimde azinliktadir.
4. Accuracy tek basina yeterli bir basari olcutu degildir.
5. Regresyonda yuksek fiyat R2 degeri tek basina
   getiri tahmin basarisini kanitlamaz.
6. KNN Regression egitim verisinde kendisini komsu
   olarak kullanabilir. Egitim R2 degeri bu nedenle
   genelleme basarisi olarak yorumlanmamalidir.
7. Temel modeller makine ogrenmesi modellerinden
   daha basarili oldugunda aday olarak korunmustur.
8. Gelismis regresyon hiperparametreleri kapsamli
   olarak optimize edilmemistir.
9. Finansal piyasalarda rejim degisiklikleri ve
   zamansal bagimliliklar bulunmaktadir.
10. Tahmin ufuklari takvim gunu degil gozlem sayisidir.
11. Bu modeller yatirim getirisi garantisi vermez.
12. Veri bolumu ve temel metrik uyumu, tahmin
    tarihlerinin birebir ayni oldugunu tek basina
    kanitlamaz.
13. Nihai testten once aday modeller ve secim
    kurallari sabitlenmelidir.
14. Makroekonomik veri yayin tarihleri ve tarihsel
    veri revizyonlari tam olarak dogrulanmamistir.
15. Dogrulama verisindeki en iyi model secimi
    iyimser performans tahminine neden olabilir.
16. Siniflandirma Macro F1 ile regresyon RMSE
    farkli gorevlerin metrikleridir ve dogrudan
    birbirleriyle karsilastirilmamalidir.
17. Temel modelden daha iyi getiri RMSE degeri,
    daha iyi fiyat RMSE degerini garanti etmez.
"""

limitations_path = (
    REG_REPORT_DIR / "stage7_limitations.txt"
)

limitations_path.write_text(
    limitations_text.strip(),
    encoding="utf-8"
)

print("Kaydedildi: stage7_limitations.txt")

# ============================================================
# 15. NIHAI KONTROLLER
# ============================================================

assert len(all_regression_results) == 90

assert len(classification_final) == 30

assert len(final_regression_selection) == 18

assert ml_selected_count + baseline_selected_count == 18

assert len(final_regression_summary) == 5

assert len(final_horizon_summary) == 15

for filename in final_reports:

    path = REG_REPORT_DIR / filename

    assert path.exists()
    assert path.stat().st_size > 0

graph_files = [
    "final_regression_ranking.png",
    "final_baseline_comparison.png",
    "final_horizon_comparison.png",
    "final_selected_models_heatmap.png",
    "final_regression_r2.png"
]

for filename in graph_files:

    path = REG_REPORT_DIR / filename

    assert path.exists()
    assert path.stat().st_size > 0

assert limitations_path.exists()

# ============================================================
# 16. ASAMA 7 GENEL OZETI
# ============================================================

print("\n" + "=" * 65)
print("BORSAIQ - ASAMA 7.6 GENEL OZETI")
print("=" * 65)

print("Siniflandirma algoritmasi: 5")
print("Siniflandirma modeli: 30")

print("Regresyon algoritmasi: 5")
print("Regresyon modeli: 90")

print("Toplam model: 120")
print("Varlik sayisi: 6")
print("Regresyon tahmin ufku: 3")

print(
    "\nEn iyi siniflandirma algoritmasi:",
    best_classifier["algorithm"]
)

print(
    "En iyi ortalama Macro F1:",
    round(
        best_classifier["mean_macro_f1"],
        4
    )
)

print(
    "\nEn iyi regresyon algoritmasi:",
    best_regressor["algorithm"]
)

print(
    "Ortalama RMSE iyilesmesi (%):",
    round(
        best_regressor["mean_rmse_improvement_pct"],
        4
    )
)

print(
    "\nSifir getiri temel modelini gecen:",
    all_regression_results["beats_zero_baseline"].sum(),
    "/ 90"
)

print(
    "Ortalama getiri temel modelini gecen:",
    all_regression_results["beats_mean_baseline"].sum(),
    "/ 90"
)

print(
    "Her iki temel modeli gecen:",
    all_regression_results["beats_both_baselines"].sum(),
    "/ 90"
)

print(
    "Pozitif R2 degerine sahip:",
    all_regression_results["positive_r2"].sum(),
    "/ 90"
)

print(
    "\nSecilen makine ogrenmesi adayi:",
    ml_selected_count,
    "/ 18"
)

print(
    "Secilen temel model adayi:",
    baseline_selected_count,
    "/ 18"
)

print("\nOlusturulan CSV: 7")
print("Olusturulan grafik: 5")
print("Akademik sinirlilik raporu: 1")

print(
    "Toplam islem suresi (saniye):",
    round(
        time.perf_counter() - start_time,
        2
    )
)

print("Yeni model egitimi: YOK")
print("Test verisi: Kullanilmadi")
print("Rapor klasoru:", REG_REPORT_DIR)

print("\nTum kontroller: BASARILI")
print("ASAMA 7.6 TAMAMLANDI.")
print("ASAMA 7 - KNN VE REGRESYON TAMAMLANDI.")
print("PROJE ILERLEMESI: %70")
print("SIRADAKI: ASAMA 8")
