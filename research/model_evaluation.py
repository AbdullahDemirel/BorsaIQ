# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 61
# ================================================================
# BORSAIQ - ASAMA 8.4
# GENEL MODEL KARSILASTIRMASI
# ================================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from IPython.display import display

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

stage_start = time.perf_counter()

print("=" * 70)
print("BORSAIQ - ASAMA 8.4")
print("GENEL MODEL KARSILASTIRMASI")
print("=" * 70)

# ================================================================
# 1. AYARLAR
# ================================================================

COMPARE_ROOT = Path(
    "/content/drive/MyDrive/BorsaIQ/reports"
)

COMPARE_DIR = COMPARE_ROOT / "model_comparison"

COMPARE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

COMPARE_ASSETS = [
    "brent",
    "eur_try",
    "gold",
    "silver",
    "usd_try",
    "wti"
]

COMPARE_ASSET_NAMES = {
    "brent": "Brent Petrol",
    "eur_try": "Euro/TL",
    "gold": "Altin",
    "silver": "Gumus",
    "usd_try": "Dolar/TL",
    "wti": "WTI Petrol"
}

COMPARE_ALGORITHMS = [
    "ID3",
    "C4.5",
    "Gini",
    "Twoing",
    "KNN",
    "Logistic Regression",
    "Random Forest",
    "XGBoost"
]

COMPARE_METRICS = [
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_macro_f1"
]

COMPARE_REQUIRED_COLUMNS = [
    "asset",
    "algorithm",
    "train_samples",
    "validation_samples",
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_macro_f1",
    "baseline_accuracy",
    "baseline_balanced_accuracy",
    "baseline_macro_f1"
]

COMPARE_EXPECTED_TRAIN = {
    "brent": 3325,
    "eur_try": 3816,
    "gold": 4567,
    "silver": 4567,
    "usd_try": 3816,
    "wti": 4572
}

COMPARE_EXPECTED_VALIDATION = {
    "brent": 722,
    "eur_try": 828,
    "gold": 988,
    "silver": 989,
    "usd_try": 828,
    "wti": 969
}

# ================================================================
# 2. ALGORITMA ISIMLERINI STANDARTLASTIR
# ================================================================

def compare_normalize_algorithm(value):

    key = (
        str(value)
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )

    aliases = {
        "id3": "ID3",
        "c4.5": "C4.5",
        "c45": "C4.5",
        "c4 5": "C4.5",
        "gini": "Gini",
        "cart": "Gini",
        "cart gini": "Gini",
        "gini index": "Gini",
        "twoing": "Twoing",
        "knn": "KNN",
        "k nearest neighbors": "KNN",
        "logistic regression": "Logistic Regression",
        "logistic": "Logistic Regression",
        "random forest": "Random Forest",
        "rf": "Random Forest",
        "xgboost": "XGBoost",
        "xgb": "XGBoost"
    }

    return aliases.get(key, str(value).strip())


# ================================================================
# 3. KARAR AGACI RAPORLARINI BUL
# ================================================================

tree_report_dir = (
    COMPARE_ROOT / "decision_trees"
)

tree_candidates = []

tree_required = [
    "asset",
    "algorithm",
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_macro_f1",
    "baseline_accuracy",
    "baseline_balanced_accuracy",
    "baseline_macro_f1"
]

for csv_path in sorted(
    tree_report_dir.rglob("*.csv")
):

    try:

        candidate = pd.read_csv(csv_path)

        if not set(tree_required).issubset(
            candidate.columns
        ):
            continue

        candidate["algorithm"] = (
            candidate["algorithm"]
            .map(compare_normalize_algorithm)
        )

        candidate = candidate[
            candidate["algorithm"].isin([
                "ID3",
                "C4.5",
                "Gini",
                "Twoing"
            ])
        ].copy()

        if len(candidate) != 24:
            continue

        if candidate.duplicated(
            ["asset", "algorithm"]
        ).any():
            continue

        if candidate["algorithm"].nunique() != 4:
            continue

        if candidate["asset"].nunique() != 6:
            continue

        tree_candidates.append(
            (csv_path, candidate)
        )

    except Exception:
        continue

assert tree_candidates, (
    "24 secilmis karar agaci modelini "
    "iceren rapor bulunamadi."
)

# Birden fazla rapor varsa metrikleri karsilastir

tree_path, tree_compare_df = tree_candidates[0]

tree_reference = (
    tree_compare_df
    .sort_values(["asset", "algorithm"])
    .reset_index(drop=True)
)

for other_path, other_df in tree_candidates[1:]:

    other_sorted = (
        other_df
        .sort_values(["asset", "algorithm"])
        .reset_index(drop=True)
    )

    assert tree_reference[
        ["asset", "algorithm"]
    ].equals(
        other_sorted[["asset", "algorithm"]]
    ), "Karar agaci raporlari uyumsuz."

    assert np.allclose(
        tree_reference[COMPARE_METRICS],
        other_sorted[COMPARE_METRICS],
        atol=0.0001
    ), "Karar agaci metrikleri uyumsuz."

print("\nKarar agaci raporu:", tree_path.name)
print("Karar agaci model sayisi:", len(tree_compare_df))

# ================================================================
# 4. DIGER MODEL RAPORLARINI YUKLE
# ================================================================

report_sources = [
    (
        "KNN",
        COMPARE_ROOT / "knn" /
        "knn_model_results.csv"
    ),
    (
        "Logistic Regression",
        COMPARE_ROOT / "machine_learning" /
        "logistic_model_results.csv"
    ),
    (
        "Random Forest",
        COMPARE_ROOT / "machine_learning" /
        "rf_model_results.csv"
    ),
    (
        "XGBoost",
        COMPARE_ROOT / "machine_learning" /
        "xgb_model_results.csv"
    )
]

compare_frames = []

tree_compare_df["source_report"] = str(
    tree_path.relative_to(COMPARE_ROOT)
)

# Karar agaci raporunda kayit sayisi yoksa
# daha once dogrulanan sayilari kullan.

tree_compare_df["sample_counts_source"] = (
    "original_report"
)

for column, expected in [
    (
        "train_samples",
        COMPARE_EXPECTED_TRAIN
    ),
    (
        "validation_samples",
        COMPARE_EXPECTED_VALIDATION
    )
]:

    if column not in tree_compare_df.columns:

        tree_compare_df[column] = (
            tree_compare_df["asset"].map(expected)
        )

        tree_compare_df["sample_counts_source"] = (
            "previously_verified_counts"
        )

compare_frames.append(tree_compare_df)

for algorithm, report_path in report_sources:

    assert report_path.exists(), (
        f"Rapor bulunamadi: {report_path}"
    )

    df = pd.read_csv(report_path)

    df["algorithm"] = algorithm

    df["source_report"] = str(
        report_path.relative_to(COMPARE_ROOT)
    )

    df["sample_counts_source"] = "original_report"

    assert len(df) == 6, (
        f"{algorithm}: Model sayisi hatali."
    )

    compare_frames.append(df)

    print(
        f"{algorithm}: "
        f"{len(df)} model yuklendi."
    )

# ================================================================
# 5. TUM MODELLERI BIRLESTIR
# ================================================================

all_models_df = pd.concat(
    compare_frames,
    ignore_index=True,
    sort=False
)

missing_columns = [
    col for col in COMPARE_REQUIRED_COLUMNS
    if col not in all_models_df.columns
]

assert not missing_columns, (
    f"Eksik sutunlar: {missing_columns}"
)

assert len(all_models_df) == 48

assert not all_models_df.duplicated(
    ["asset", "algorithm"]
).any()

assert set(all_models_df["algorithm"]) == set(
    COMPARE_ALGORITHMS
)

assert set(all_models_df["asset"]) == set(
    COMPARE_ASSETS
)

assert not all_models_df[
    COMPARE_REQUIRED_COLUMNS
].isna().any().any()

for column in [
    *COMPARE_METRICS,
    "baseline_accuracy",
    "baseline_balanced_accuracy",
    "baseline_macro_f1"
]:

    assert all_models_df[column].between(
        0, 1
    ).all(), f"Gecersiz metrik: {column}"

for asset in COMPARE_ASSETS:

    subset = all_models_df[
        all_models_df["asset"] == asset
    ]

    assert len(subset) == 8

    assert (
        subset["train_samples"]
        == COMPARE_EXPECTED_TRAIN[asset]
    ).all()

    assert (
        subset["validation_samples"]
        == COMPARE_EXPECTED_VALIDATION[asset]
    ).all()

    for column in [
        "baseline_accuracy",
        "baseline_balanced_accuracy",
        "baseline_macro_f1"
    ]:

        assert np.allclose(
            subset[column],
            subset[column].iloc[0],
            atol=0.0001
        ), (
            f"{asset}: "
            f"{column} uyumsuz."
        )

all_models_df["accuracy_gain_pp"] = (
    all_models_df["validation_accuracy"]
    - all_models_df["baseline_accuracy"]
) * 100

all_models_df["macro_f1_gain"] = (
    all_models_df["validation_macro_f1"]
    - all_models_df["baseline_macro_f1"]
)

all_models_df["balanced_accuracy_gain_pp"] = (
    all_models_df["validation_balanced_accuracy"]
    - all_models_df["baseline_balanced_accuracy"]
) * 100

all_models_df = all_models_df.sort_values(
    [
        "asset",
        "validation_macro_f1",
        "validation_balanced_accuracy",
        "validation_accuracy",
        "algorithm"
    ],
    ascending=[
        True,
        False,
        False,
        False,
        True
    ]
).reset_index(drop=True)

all_models_df["asset_rank"] = (
    all_models_df.groupby("asset")
    .cumcount() + 1
)

print("\n48 model birlestirildi.")
print("Veri ve metrik kontrolleri: BASARILI")

print("\nTUM MODEL SONUCLARI")

display(
    all_models_df[
        [
            "asset",
            "algorithm",
            "asset_rank",
            *COMPARE_METRICS,
            "baseline_macro_f1",
            "macro_f1_gain"
        ]
    ].round(4)
)

# ================================================================
# 6. GENEL ALGORITMA SIRALAMASI
# ================================================================

algorithm_summary_df = (
    all_models_df
    .groupby("algorithm")
    .agg(
        model_count=("asset", "count"),

        mean_accuracy=(
            "validation_accuracy", "mean"
        ),

        mean_balanced_accuracy=(
            "validation_balanced_accuracy", "mean"
        ),

        mean_macro_f1=(
            "validation_macro_f1", "mean"
        ),

        std_macro_f1=(
            "validation_macro_f1", "std"
        ),

        min_macro_f1=(
            "validation_macro_f1", "min"
        ),

        max_macro_f1=(
            "validation_macro_f1", "max"
        ),

        mean_baseline_macro_f1=(
            "baseline_macro_f1", "mean"
        ),

        mean_macro_f1_gain=(
            "macro_f1_gain", "mean"
        ),

        mean_accuracy_gain_pp=(
            "accuracy_gain_pp", "mean"
        )
    )
    .reset_index()
)

algorithm_summary_df = (
    algorithm_summary_df.sort_values(
        [
            "mean_macro_f1",
            "mean_balanced_accuracy",
            "mean_accuracy",
            "algorithm"
        ],
        ascending=[
            False,
            False,
            False,
            True
        ]
    )
    .reset_index(drop=True)
)

algorithm_summary_df.insert(
    0,
    "rank",
    np.arange(
        1,
        len(algorithm_summary_df) + 1
    )
)

print("\nGENEL ALGORITMA SIRALAMASI")

display(
    algorithm_summary_df.round(4)
)

# ================================================================
# 7. VARLIK BAZINDA EN IYI MODEL SECIMI
# ================================================================

best_models_df = (
    all_models_df[
        all_models_df["asset_rank"] == 1
    ]
    .copy()
    .reset_index(drop=True)
)

assert len(best_models_df) == 6

assert best_models_df["asset"].nunique() == 6

best_models_df["selection_metric"] = (
    "validation_macro_f1"
)

best_models_df["selection_locked"] = True

best_models_df["test_used_for_selection"] = False

# En iyi model ile ikinci model arasindaki fark

runner_up_df = (
    all_models_df[
        all_models_df["asset_rank"] == 2
    ][
        [
            "asset",
            "algorithm",
            "validation_macro_f1"
        ]
    ]
    .rename(columns={
        "algorithm": "runner_up_algorithm",
        "validation_macro_f1":
            "runner_up_macro_f1"
    })
)

best_models_df = best_models_df.merge(
    runner_up_df,
    on="asset",
    how="left",
    validate="one_to_one"
)

best_models_df["runner_up_gap"] = (
    best_models_df["validation_macro_f1"]
    - best_models_df["runner_up_macro_f1"]
)

assert (
    best_models_df["runner_up_gap"] >= -1e-10
).all()

print("\nVARLIK BAZINDA SECILEN MODELLER")

display(
    best_models_df[
        [
            "asset",
            "algorithm",
            *COMPARE_METRICS,
            "runner_up_algorithm",
            "runner_up_macro_f1",
            "runner_up_gap"
        ]
    ].round(4)
)

# ================================================================
# 8. ALGORITMA GALIBIYET SAYILARI
# ================================================================

algorithm_wins_df = (
    best_models_df["algorithm"]
    .value_counts()
    .reindex(
        COMPARE_ALGORITHMS,
        fill_value=0
    )
    .rename_axis("algorithm")
    .reset_index(name="asset_wins")
)

algorithm_wins_df = (
    algorithm_wins_df.sort_values(
        "asset_wins",
        ascending=False
    )
    .reset_index(drop=True)
)

assert algorithm_wins_df[
    "asset_wins"
].sum() == 6

print("\nALGORITMA GALIBIYETLERI")

display(algorithm_wins_df)

# ================================================================
# 9. EK TEMEL MODEL KARSILASTIRMALARI
# ================================================================

assert "train_data" in globals()
assert "validation_data" in globals()

COMPARE_FEATURES = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

COMPARE_TARGET = "target_direction_1"

COMPARE_CLASSES = [-1, 0, 1]

def compare_encode_labels(series):

    numeric = pd.to_numeric(
        series,
        errors="coerce"
    )

    if numeric.notna().all():

        values = set(numeric.unique())

        if values.issubset({-1, 0, 1}):

            return numeric.to_numpy(
                dtype=np.int64
            )

        raise ValueError(
            f"Beklenmeyen sayisal sinif: {values}"
        )

    normalized = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    encoded = normalized.map({
        "dusus": -1,
        "düşüş": -1,
        "down": -1,
        "sabit": 0,
        "flat": 0,
        "yukselis": 1,
        "yükseliş": 1,
        "up": 1
    })

    assert not encoded.isna().any()

    return encoded.to_numpy(
        dtype=np.int64
    )


def compare_baseline_metrics(
    y_true,
    y_pred
):

    return {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true, y_pred
            ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=COMPARE_CLASSES,
            average="macro",
            zero_division=0
        )
    }


baseline_records = []

for asset in COMPARE_ASSETS:

    train_asset = (
        train_data[
            train_data["asset"] == asset
        ]
        .dropna(
            subset=COMPARE_FEATURES
            + [COMPARE_TARGET]
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    val_asset = (
        validation_data[
            validation_data["asset"] == asset
        ]
        .dropna(
            subset=COMPARE_FEATURES
            + [COMPARE_TARGET]
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    assert len(train_asset) == (
        COMPARE_EXPECTED_TRAIN[asset]
    )

    assert len(val_asset) == (
        COMPARE_EXPECTED_VALIDATION[asset]
    )

    assert (
        pd.to_datetime(
            train_asset["date"]
        ).max()
        <
        pd.to_datetime(
            val_asset["date"]
        ).min()
    )

    y_train = compare_encode_labels(
        train_asset[COMPARE_TARGET]
    )

    y_val = compare_encode_labels(
        val_asset[COMPARE_TARGET]
    )

    majority_class = int(
        pd.Series(y_train)
        .value_counts()
        .idxmax()
    )

    baseline_predictions = {

        "Train Majority": np.full(
            len(y_val),
            majority_class
        ),

        "Always Up": np.full(
            len(y_val), 1
        ),

        "Always Down": np.full(
            len(y_val), -1
        ),

        "Always Flat": np.zeros(
            len(y_val),
            dtype=np.int64
        ),

        "Persistence": np.sign(
            val_asset["return_1"]
            .to_numpy(dtype=float)
        ).astype(np.int64)
    }

    for baseline_name, predictions in (
        baseline_predictions.items()
    ):

        metrics = compare_baseline_metrics(
            y_val,
            predictions
        )

        if baseline_name == "Train Majority":

            reference = best_models_df[
                best_models_df["asset"] == asset
            ].iloc[0]

            assert np.isclose(
                metrics["macro_f1"],
                reference["baseline_macro_f1"],
                atol=0.0001
            )

            assert np.isclose(
                metrics["accuracy"],
                reference["baseline_accuracy"],
                atol=0.0001
            )

        baseline_records.append({
            "asset": asset,
            "baseline": baseline_name,
            "validation_samples": len(y_val),
            **metrics
        })

extended_baselines_df = pd.DataFrame(
    baseline_records
)

assert len(extended_baselines_df) == 30

print("\nEK TEMEL MODEL SONUCLARI")

display(
    extended_baselines_df.round(4)
)

# ================================================================
# 10. EN GUCLU TEMEL MODEL ILE KARSILASTIR
# ================================================================

strongest_baseline_df = (
    extended_baselines_df
    .sort_values(
        [
            "asset",
            "macro_f1",
            "balanced_accuracy",
            "accuracy",
            "baseline"
        ],
        ascending=[
            True,
            False,
            False,
            False,
            True
        ]
    )
    .drop_duplicates(
        "asset",
        keep="first"
    )
    .rename(columns={
        "baseline": "strongest_baseline",
        "macro_f1": "strongest_baseline_macro_f1",
        "accuracy": "strongest_baseline_accuracy",
        "balanced_accuracy":
            "strongest_baseline_balanced_accuracy"
    })
)

best_vs_baseline_df = best_models_df.merge(
    strongest_baseline_df[
        [
            "asset",
            "strongest_baseline",
            "strongest_baseline_macro_f1",
            "strongest_baseline_accuracy",
            "strongest_baseline_balanced_accuracy"
        ]
    ],
    on="asset",
    how="left",
    validate="one_to_one"
)

best_vs_baseline_df["strongest_baseline_f1_gain"] = (
    best_vs_baseline_df["validation_macro_f1"]
    -
    best_vs_baseline_df["strongest_baseline_macro_f1"]
)

best_vs_baseline_df["beats_strongest_baseline"] = (
    best_vs_baseline_df[
        "strongest_baseline_f1_gain"
    ] > 0
)

print("\nEN IYI MODEL - EN GUCLU TEMEL MODEL")

display(
    best_vs_baseline_df[
        [
            "asset",
            "algorithm",
            "validation_macro_f1",
            "strongest_baseline",
            "strongest_baseline_macro_f1",
            "strongest_baseline_f1_gain",
            "beats_strongest_baseline"
        ]
    ].round(4)
)

# ================================================================
# 11. PERFORMANS MATRISLERI
# ================================================================

macro_f1_matrix = (
    all_models_df.pivot(
        index="algorithm",
        columns="asset",
        values="validation_macro_f1"
    )
    .reindex(
        index=algorithm_summary_df["algorithm"],
        columns=COMPARE_ASSETS
    )
)

accuracy_matrix = (
    all_models_df.pivot(
        index="algorithm",
        columns="asset",
        values="validation_accuracy"
    )
    .reindex(
        index=algorithm_summary_df["algorithm"],
        columns=COMPARE_ASSETS
    )
)

balanced_accuracy_matrix = (
    all_models_df.pivot(
        index="algorithm",
        columns="asset",
        values="validation_balanced_accuracy"
    )
    .reindex(
        index=algorithm_summary_df["algorithm"],
        columns=COMPARE_ASSETS
    )
)

rank_matrix = (
    all_models_df.pivot(
        index="algorithm",
        columns="asset",
        values="asset_rank"
    )
    .reindex(
        index=algorithm_summary_df["algorithm"],
        columns=COMPARE_ASSETS
    )
)

for matrix in [
    macro_f1_matrix,
    accuracy_matrix,
    balanced_accuracy_matrix,
    rank_matrix
]:

    assert matrix.shape == (8, 6)
    assert not matrix.isna().any().any()

# ================================================================
# 12. GRAFIK AYARLARI
# ================================================================

sns.set_theme(
    style="whitegrid",
    context="notebook"
)

compare_graph_count = 0

COMPARE_PRIMARY = "#0f766e"
COMPARE_SECONDARY = "#356b99"
COMPARE_ACCENT = "#d97706"

def compare_save_figure(
    fig,
    filename
):

    global compare_graph_count

    output_path = COMPARE_DIR / filename

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    compare_graph_count += 1

    plt.show()
    plt.close(fig)


# ================================================================
# 13. GRAFIK 1 - GENEL ALGORITMA SIRALAMASI
# ================================================================

plot_df = algorithm_summary_df.sort_values(
    "mean_macro_f1",
    ascending=True
)

fig, ax = plt.subplots(
    figsize=(13, 7)
)

colors = [
    COMPARE_PRIMARY
    if rank == 1
    else COMPARE_SECONDARY
    for rank in plot_df["rank"]
]

bars = ax.barh(
    plot_df["algorithm"],
    plot_df["mean_macro_f1"],
    color=colors
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=6
)

ax.set_xlim(0, 1)

ax.set_xlabel("Ortalama Macro F1")

ax.set_title(
    "BorsaIQ - Genel Algoritma Siralamasi",
    fontsize=16
)

fig.tight_layout()

compare_save_figure(
    fig,
    "01_algorithm_ranking.png"
)

# ================================================================
# 14. GRAFIK 2 - UC METRIK KARSILASTIRMASI
# ================================================================

fig, ax = plt.subplots(
    figsize=(16, 7)
)

x = np.arange(
    len(algorithm_summary_df)
)

width = 0.25

for offset, column, label, color in [
    (
        -width,
        "mean_accuracy",
        "Accuracy",
        COMPARE_SECONDARY
    ),
    (
        0,
        "mean_balanced_accuracy",
        "Balanced Accuracy",
        COMPARE_ACCENT
    ),
    (
        width,
        "mean_macro_f1",
        "Macro F1",
        COMPARE_PRIMARY
    )
]:

    ax.bar(
        x + offset,
        algorithm_summary_df[column],
        width,
        label=label,
        color=color
    )

ax.set_xticks(x)

ax.set_xticklabels(
    algorithm_summary_df["algorithm"],
    rotation=20,
    ha="right"
)

ax.set_ylim(0, 1)

ax.set_ylabel("Ortalama skor")

ax.set_title(
    "BorsaIQ - Cok Metrikli Model Karsilastirmasi",
    fontsize=16
)

ax.legend()

fig.tight_layout()

compare_save_figure(
    fig,
    "02_multi_metric_comparison.png"
)

# ================================================================
# 15. GRAFIK 3, 4, 5 - PERFORMANS HEATMAP
# ================================================================

heatmap_settings = [
    (
        macro_f1_matrix,
        "Macro F1",
        "03_macro_f1_heatmap.png"
    ),
    (
        accuracy_matrix,
        "Accuracy",
        "04_accuracy_heatmap.png"
    ),
    (
        balanced_accuracy_matrix,
        "Balanced Accuracy",
        "05_balanced_accuracy_heatmap.png"
    )
]

for matrix, title, filename in heatmap_settings:

    fig, ax = plt.subplots(
        figsize=(13, 8)
    )

    plot_matrix = matrix.rename(
        columns=COMPARE_ASSET_NAMES
    )

    sns.heatmap(
        plot_matrix,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(
        f"BorsaIQ - {title} Performans Matrisi",
        fontsize=16
    )

    ax.set_xlabel("Finansal varlik")
    ax.set_ylabel("Algoritma")

    fig.tight_layout()

    compare_save_figure(
        fig,
        filename
    )

# ================================================================
# 16. GRAFIK 6 - VARLIK BAZINDA SIRALAMA
# ================================================================

fig, ax = plt.subplots(
    figsize=(13, 8)
)

sns.heatmap(
    rank_matrix.rename(
        columns=COMPARE_ASSET_NAMES
    ),
    annot=True,
    fmt="d",
    cmap="RdYlGn_r",
    vmin=1,
    vmax=8,
    linewidths=0.5,
    ax=ax
)

ax.set_title(
    "BorsaIQ - Varlik Bazinda Algoritma Siralamasi",
    fontsize=16
)

ax.set_xlabel("Finansal varlik")
ax.set_ylabel("Algoritma")

fig.tight_layout()

compare_save_figure(
    fig,
    "06_asset_algorithm_ranks.png"
)

# ================================================================
# 17. GRAFIK 7 - ALGORITMA GALIBIYETLERI
# ================================================================

fig, ax = plt.subplots(
    figsize=(12, 6)
)

wins_plot = algorithm_wins_df.sort_values(
    "asset_wins",
    ascending=True
)

bars = ax.barh(
    wins_plot["algorithm"],
    wins_plot["asset_wins"],
    color=COMPARE_PRIMARY
)

ax.bar_label(
    bars,
    fmt="%d",
    padding=5
)

ax.set_xlim(0, 6.5)

ax.set_xticks(
    np.arange(0, 7)
)

ax.set_xlabel(
    "Birinci olunan varlik sayisi"
)

ax.set_title(
    "BorsaIQ - Algoritma Galibiyetleri",
    fontsize=16
)

fig.tight_layout()

compare_save_figure(
    fig,
    "07_algorithm_wins.png"
)

# ================================================================
# 18. GRAFIK 8 - EN GUCLU TEMEL MODEL
# ================================================================

baseline_plot = (
    best_vs_baseline_df
    .set_index("asset")
    .reindex(COMPARE_ASSETS)
    .reset_index()
)

fig, ax = plt.subplots(
    figsize=(15, 7)
)

x = np.arange(len(baseline_plot))
width = 0.35

bars1 = ax.bar(
    x - width / 2,
    baseline_plot["validation_macro_f1"],
    width,
    label="Secilen model",
    color=COMPARE_PRIMARY
)

bars2 = ax.bar(
    x + width / 2,
    baseline_plot["strongest_baseline_macro_f1"],
    width,
    label="En guclu temel model",
    color=COMPARE_SECONDARY
)

ax.bar_label(
    bars1,
    fmt="%.3f",
    padding=4
)

ax.bar_label(
    bars2,
    fmt="%.3f",
    padding=4
)

ax.set_xticks(x)

ax.set_xticklabels([
    COMPARE_ASSET_NAMES[asset]
    for asset in COMPARE_ASSETS
])

ax.set_ylim(0, 1)

ax.set_ylabel("Macro F1")

ax.set_title(
    "BorsaIQ - Secilen Modeller ve Temel Modeller",
    fontsize=16
)

ax.legend()

fig.tight_layout()

compare_save_figure(
    fig,
    "08_strongest_baseline_comparison.png"
)

# ================================================================
# 19. GRAFIK 9 - ALGORITMA PERFORMANS DAGILIMI
# ================================================================

fig, ax = plt.subplots(
    figsize=(15, 7)
)

sns.boxplot(
    data=all_models_df,
    x="algorithm",
    y="validation_macro_f1",
    order=algorithm_summary_df[
        "algorithm"
    ].tolist(),
    color="#b5d8d3",
    ax=ax
)

sns.stripplot(
    data=all_models_df,
    x="algorithm",
    y="validation_macro_f1",
    order=algorithm_summary_df[
        "algorithm"
    ].tolist(),
    color="#164e63",
    size=7,
    jitter=False,
    ax=ax
)

ax.tick_params(
    axis="x",
    rotation=20
)

ax.set_title(
    "BorsaIQ - Varliklar Arasi Model Performansi",
    fontsize=16
)

ax.set_xlabel("Algoritma")
ax.set_ylabel("Macro F1")

fig.tight_layout()

compare_save_figure(
    fig,
    "09_model_performance_distribution.png"
)

# ================================================================
# 20. GRAFIK 10 - TEMEL MODELE KATKI
# ================================================================

gain_matrix = (
    all_models_df.pivot(
        index="algorithm",
        columns="asset",
        values="macro_f1_gain"
    )
    .reindex(
        index=algorithm_summary_df["algorithm"],
        columns=COMPARE_ASSETS
    )
)

fig, ax = plt.subplots(
    figsize=(13, 8)
)

sns.heatmap(
    gain_matrix.rename(
        columns=COMPARE_ASSET_NAMES
    ),
    annot=True,
    fmt=".4f",
    cmap="RdYlGn",
    center=0,
    linewidths=0.5,
    ax=ax
)

ax.set_title(
    "BorsaIQ - Temel Modele Gore Macro F1 Kazanci",
    fontsize=16
)

ax.set_xlabel("Finansal varlik")
ax.set_ylabel("Algoritma")

fig.tight_layout()

compare_save_figure(
    fig,
    "10_baseline_f1_gain.png"
)

# ================================================================
# 21. CSV RAPORLARINI KAYDET
# ================================================================

compare_reports = {

    "all_model_results.csv":
        all_models_df,

    "algorithm_summary.csv":
        algorithm_summary_df,

    "best_models_by_asset.csv":
        best_models_df,

    "algorithm_wins.csv":
        algorithm_wins_df,

    "extended_baselines.csv":
        extended_baselines_df,

    "best_vs_strongest_baseline.csv":
        best_vs_baseline_df,

    "macro_f1_matrix.csv":
        macro_f1_matrix.reset_index(),

    "accuracy_matrix.csv":
        accuracy_matrix.reset_index(),

    "balanced_accuracy_matrix.csv":
        balanced_accuracy_matrix.reset_index(),

    "algorithm_rank_matrix.csv":
        rank_matrix.reset_index(),

    "baseline_f1_gain_matrix.csv":
        gain_matrix.reset_index()
}

print("\nRAPORLAR KAYDEDILIYOR")

for filename, dataframe in compare_reports.items():

    output_path = COMPARE_DIR / filename

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    print("Kaydedildi:", filename)

# ================================================================
# 22. NIHAI TEST ONCESI MODEL SECIMINI SABITLE
# ================================================================

locked_selection_path = (
    COMPARE_DIR /
    "locked_model_selection.csv"
)

locked_selection_df = best_models_df.copy()

locked_selection_df.to_csv(
    locked_selection_path,
    index=False,
    encoding="utf-8-sig"
)

locked_selection_check = pd.read_csv(
    locked_selection_path
)

assert len(locked_selection_check) == 6

assert locked_selection_check[
    "selection_locked"
].all()

assert not locked_selection_check[
    "test_used_for_selection"
].any()

assert locked_selection_check[
    ["asset", "algorithm"]
].equals(
    best_models_df[
        ["asset", "algorithm"]
    ].reset_index(drop=True)
)

print(
    "\nModel secimleri sabitlendi:",
    locked_selection_path.name
)

# ================================================================
# 23. NIHAI KONTROLLER
# ================================================================

assert len(all_models_df) == 48

assert len(algorithm_summary_df) == 8

assert len(best_models_df) == 6

assert len(extended_baselines_df) == 30

assert len(compare_reports) + 1 == 12

assert compare_graph_count == 10

total_baseline_f1_wins = int(
    (
        all_models_df["macro_f1_gain"] > 0
    ).sum()
)

total_baseline_accuracy_wins = int(
    (
        all_models_df["accuracy_gain_pp"] > 0
    ).sum()
)

strongest_baseline_wins = int(
    best_vs_baseline_df[
        "beats_strongest_baseline"
    ].sum()
)

best_general_algorithm = (
    algorithm_summary_df.iloc[0]
)

best_single_model = (
    all_models_df.sort_values(
        "validation_macro_f1",
        ascending=False
    ).iloc[0]
)

selected_mean_f1 = (
    best_models_df[
        "validation_macro_f1"
    ].mean()
)

selected_mean_accuracy = (
    best_models_df[
        "validation_accuracy"
    ].mean()
)

selected_mean_balanced_accuracy = (
    best_models_df[
        "validation_balanced_accuracy"
    ].mean()
)

total_seconds = (
    time.perf_counter() - stage_start
)

# ================================================================
# 24. GENEL OZET
# ================================================================

print("\n" + "=" * 70)
print("BORSAIQ - ASAMA 8.4 GENEL OZETI")
print("=" * 70)

print(
    "Karsilastirilan algoritma:",
    len(algorithm_summary_df)
)

print(
    "Karsilastirilan model:",
    len(all_models_df)
)

print(
    "Finansal varlik:",
    len(COMPARE_ASSETS)
)

print(
    "Ek temel model degerlendirmesi:",
    len(extended_baselines_df)
)

print(
    "Benzersiz egitim kaydi:",
    sum(COMPARE_EXPECTED_TRAIN.values())
)

print(
    "Benzersiz dogrulama kaydi:",
    sum(COMPARE_EXPECTED_VALIDATION.values())
)

print(
    "\nGenel olarak en iyi algoritma:",
    best_general_algorithm["algorithm"]
)

print(
    "En iyi algoritma ortalama Macro F1:",
    round(
        best_general_algorithm[
            "mean_macro_f1"
        ],
        4
    )
)

print(
    "\nEn iyi tekil model:",
    best_single_model["algorithm"]
)

print(
    "En iyi tekil model varligi:",
    best_single_model["asset"]
)

print(
    "En iyi tekil model Macro F1:",
    round(
        best_single_model[
            "validation_macro_f1"
        ],
        4
    )
)

print(
    "\nSecilen model sayisi:",
    len(best_models_df)
)

print(
    "Secilen modeller ortalama Accuracy (%):",
    round(
        selected_mean_accuracy * 100,
        4
    )
)

print(
    "Secilen modeller ortalama Balanced Accuracy (%):",
    round(
        selected_mean_balanced_accuracy * 100,
        4
    )
)

print(
    "Secilen modeller ortalama Macro F1:",
    round(selected_mean_f1, 4)
)

print(
    "\nMacro F1 ile temel modeli gecen:",
    f"{total_baseline_f1_wins} / 48"
)

print(
    "Accuracy ile temel modeli gecen:",
    f"{total_baseline_accuracy_wins} / 48"
)

print(
    "En guclu temel modeli gecen secilmis model:",
    f"{strongest_baseline_wins} / 6"
)

print("\nVARLIK BAZINDA SABITLENEN MODELLER")

for _, row in best_models_df.iterrows():

    print(
        f"{row['asset']:10s}"
        f" | {row['algorithm']:20s}"
        f" | Macro F1: "
        f"{row['validation_macro_f1']:.4f}"
    )

print(
    "\nOlusturulan CSV:",
    len(compare_reports) + 1
)

print(
    "Olusturulan grafik:",
    compare_graph_count
)

print(
    "Toplam islem suresi (saniye):",
    round(total_seconds, 2)
)

print("Yeni model egitimi: Yapilmadi")
print("Test verisi: Kullanilmadi")
print("Model secimi: Sabitlendi")
print("Rapor klasoru:", COMPARE_DIR)

print("\nTum kontroller: BASARILI")
print("ASAMA 8.4 - MODEL KARSILASTIRMASI TAMAMLANDI.")
print("PROJE ILERLEMESI: %76.7")
print("SIRADAKI: ASAMA 8.5 - NIHAI TEST")

# %% Cell 62
# ================================================================
# BORSAIQ - ASAMA 8.5
# NIHAI TEST VE GENELLEME PERFORMANSI
# ================================================================

import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from IPython.display import display

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore", category=UserWarning)

start_time = time.time()

print("=" * 70)
print("BORSAIQ - ASAMA 8.5")
print("NIHAI TEST VE GENELLEME PERFORMANSI")
print("=" * 70)


# ================================================================
# 1. PROJE AYARLARI
# ================================================================

FINAL_ROOT = Path("/content/drive/MyDrive/BorsaIQ")

FINAL_COMPARISON_DIR = (
    FINAL_ROOT / "reports" / "model_comparison"
)

FINAL_TEST_DIR = (
    FINAL_ROOT / "reports" / "final_test"
)

FINAL_TEST_DIR.mkdir(parents=True, exist_ok=True)

FINAL_FEATURES = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

FINAL_TARGET = "target_direction_1"

FINAL_ASSETS = [
    "brent",
    "eur_try",
    "gold",
    "silver",
    "usd_try",
    "wti"
]

FINAL_ASSET_NAMES = {
    "brent": "Brent Petrol",
    "eur_try": "Euro/TL",
    "gold": "Altin",
    "silver": "Gumus",
    "usd_try": "Dolar/TL",
    "wti": "WTI Petrol"
}

FINAL_CLASSES = [-1, 0, 1]

FINAL_CLASS_NAMES = [
    "Dusus",
    "Sabit",
    "Yukselis"
]

FINAL_EXPECTED_MODELS = {
    "brent": "XGBoost",
    "eur_try": "Random Forest",
    "gold": "Gini",
    "silver": "KNN",
    "usd_try": "ID3",
    "wti": "KNN"
}

sns.set_theme(style="whitegrid")

# Mevcut notebook degiskenlerini kaydet.
# Model sozluklerini tespit etmek icin kullanilacak.
FINAL_NAMESPACE = dict(globals())


# ================================================================
# 2. SABITLENEN MODELLERI YUKLE
# ================================================================

locked_path = (
    FINAL_COMPARISON_DIR / "locked_model_selection.csv"
)

assert locked_path.exists(), (
    "Sabitlenen model dosyasi bulunamadi."
)

final_locked_df = pd.read_csv(locked_path)

assert len(final_locked_df) == 6
assert final_locked_df["asset"].is_unique

locked_mapping = dict(
    zip(
        final_locked_df["asset"],
        final_locked_df["algorithm"]
    )
)

assert locked_mapping == FINAL_EXPECTED_MODELS, (
    "Sabitlenen model secimleri degismis."
)

print("\nSabitlenen model secimleri:")

display(
    final_locked_df[
        [
            "asset",
            "algorithm",
            "validation_accuracy",
            "validation_balanced_accuracy",
            "validation_macro_f1"
        ]
    ].round(4)
)

print("Model secimi kontrolu: BASARILI")


# ================================================================
# 3. ETIKET DONUSUMU
# ================================================================

def final_encode_labels(values):

    values = pd.Series(
        np.asarray(values).reshape(-1)
    )

    numeric = pd.to_numeric(
        values,
        errors="coerce"
    )

    if numeric.notna().all():

        result = numeric.to_numpy()

        assert np.isin(
            result,
            FINAL_CLASSES
        ).all()

        return result.astype(int)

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

    encoded = values.astype(str).str.strip().map(mapping)

    assert encoded.notna().all(), (
        "Bilinmeyen hedef etiketi bulundu."
    )

    return encoded.to_numpy(dtype=int)


# ================================================================
# 4. VERI HAZIRLAMA FONKSIYONU
# ================================================================

def final_prepare_asset(dataset, asset):

    required_columns = (
        ["date", "asset", FINAL_TARGET]
        + FINAL_FEATURES
    )

    missing = [
        c for c in required_columns
        if c not in dataset.columns
    ]

    assert not missing, (
        f"Eksik veri sutunlari: {missing}"
    )

    data = dataset.loc[
        dataset["asset"] == asset
    ].copy()

    data["date"] = pd.to_datetime(data["date"])

    data = data.sort_values("date")

    data = data.dropna(
        subset=FINAL_FEATURES + [FINAL_TARGET]
    ).reset_index(drop=True)

    X = data[FINAL_FEATURES].to_numpy(
        dtype=float
    )

    y = final_encode_labels(
        data[FINAL_TARGET]
    )

    assert len(data) > 0
    assert np.isfinite(X).all()
    assert not data["date"].duplicated().any()

    return data, X, y


# ================================================================
# 5. METRIK FONKSIYONU
# ================================================================

def final_metrics(y_true, y_pred):

    return {
        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred
        ),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=FINAL_CLASSES,
            average="macro",
            zero_division=0
        )
    }


# ================================================================
# 6. KARAR AGACI MODELLERINI BUL
# ================================================================

def final_find_tree_candidates(asset, algorithm):

    candidates = []
    seen = set()

    def collect(value, path, depth=0):

        if depth > 4:
            return

        path_lower = path.lower()

        if hasattr(value, "predict"):

            if (
                asset.lower() in path_lower
                and algorithm.lower() in path_lower
                and id(value) not in seen
            ):

                seen.add(id(value))

                candidates.append(
                    (path, value)
                )

            return

        if isinstance(value, dict):

            for key, item in value.items():

                collect(
                    item,
                    f"{path}/{key}",
                    depth + 1
                )

        elif isinstance(value, (tuple, list)):

            if len(value) <= 20:

                for i, item in enumerate(value):

                    collect(
                        item,
                        f"{path}/{i}",
                        depth + 1
                    )

    for name, value in FINAL_NAMESPACE.items():

        if (
            isinstance(value, dict)
            and any(
                token in name.lower()
                for token in [
                    "tree",
                    "model",
                    "id3",
                    "gini"
                ]
            )
        ):

            collect(value, name)

    return candidates


# ================================================================
# 7. MODEL TAHMIN FONKSIYONU
# ================================================================



def final_predict(
    model,
    algorithm,
    asset,
    X,
    input_mode="numpy"
):

    if algorithm == "KNN":

        X_input = knn_scalers[asset].transform(X)

    elif algorithm == "ID3":

        # ID3 egitimindeki kategorik donusumu uygula.
        train_asset, _, _ = final_prepare_asset(
            train_data,
            asset
        )

        X_numeric = pd.DataFrame(
            X,
            columns=FINAL_FEATURES
        )

        X_input = pd.DataFrame(
            index=X_numeric.index
        )

        for feature in FINAL_FEATURES:

            q1 = train_asset[feature].quantile(1 / 3)
            q2 = train_asset[feature].quantile(2 / 3)

            X_input[feature] = np.select(
                [
                    X_numeric[feature] <= q1,
                    X_numeric[feature] <= q2
                ],
                [
                    "Dusuk",
                    "Orta"
                ],
                default="Yuksek"
            )

    elif input_mode == "dataframe":

        X_input = pd.DataFrame(
            X,
            columns=FINAL_FEATURES
        )

    else:

        X_input = X

    raw_prediction = np.asarray(
        model.predict(X_input)
    ).reshape(-1)

    if algorithm == "XGBoost":

        assert np.isin(
            raw_prediction,
            [0, 1, 2]
        ).all()

        prediction = (
            raw_prediction.astype(int) - 1
        )

    else:

        prediction = final_encode_labels(
            raw_prediction
        )

    assert len(prediction) == len(X)

    return prediction



# ================================================================
# 8. MODELLERI DOGRULAMA VERISINDE KONTROL ET
# ================================================================

print("\n" + "=" * 70)
print("SABITLENEN MODELLERIN DOGRULAMA KONTROLU")
print("=" * 70)

final_selected_models = {}
final_model_input_modes = {}
final_model_sources = {}

final_validation_checks = []

# CSV yuvarlama farklari icin tolerans.
FINAL_TOLERANCE = 0.00011

for asset in FINAL_ASSETS:

    algorithm = FINAL_EXPECTED_MODELS[asset]

    locked_row = final_locked_df.loc[
        final_locked_df["asset"] == asset
    ].iloc[0]

    val_asset, X_val, y_val = final_prepare_asset(
        validation_data,
        asset
    )

    expected = np.array([
        locked_row["validation_accuracy"],
        locked_row["validation_balanced_accuracy"],
        locked_row["validation_macro_f1"]
    ], dtype=float)

    if algorithm == "KNN":

        candidates = [
            (
                f"knn_models/{asset}",
                knn_models[asset]
            )
        ]

    elif algorithm == "Random Forest":

        candidates = [
            (
                f"rf_models/{asset}",
                rf_models[asset]
            )
        ]

    elif algorithm == "XGBoost":

        candidates = [
            (
                f"xgb_models/{asset}",
                xgb_models[asset]
            )
        ]

    else:

        candidates = final_find_tree_candidates(
            asset,
            algorithm
        )

    assert candidates, (
        f"{asset} - {algorithm}: "
        "Egitilmis model bulunamadi."
    )

    matched = False
    candidate_errors = []

    for source, model in candidates:

        for mode in ["numpy", "dataframe"]:

            try:

                prediction = final_predict(
                    model,
                    algorithm,
                    asset,
                    X_val,
                    mode
                )

                scores = final_metrics(
                    y_val,
                    prediction
                )

                actual = np.array([
                    scores["accuracy"],
                    scores["balanced_accuracy"],
                    scores["macro_f1"]
                ])

                if np.allclose(
                    actual,
                    expected,
                    atol=FINAL_TOLERANCE,
                    rtol=0
                ):

                    final_selected_models[asset] = model

                    final_model_input_modes[asset] = mode

                    final_model_sources[asset] = source

                    final_validation_checks.append({
                        "asset": asset,
                        "algorithm": algorithm,
                        "source": source,
                        "input_mode": mode,
                        "expected_macro_f1": expected[2],
                        "reproduced_macro_f1": actual[2],
                        "validation_samples": len(y_val),
                        "passed": True
                    })

                    matched = True
                    break

                candidate_errors.append(
                    f"{source} / {mode}: "
                    f"Macro F1={actual[2]:.6f}"
                )

            except Exception as exc:

                candidate_errors.append(
                    f"{source} / {mode}: {exc}"
                )

        if matched:
            break

    if not matched:

        print("\nModel kontrolu basarisiz:")

        for error in candidate_errors[:10]:
            print(error)

        raise RuntimeError(
            f"{asset} - {algorithm}: "
            "Dogrulama sonuclari yeniden uretilemedi. "
            "Test baslatilmadi."
        )

    print(
        f"{asset:10s} | "
        f"{algorithm:20s} | "
        f"Macro F1: {actual[2]:.4f} | "
        "BASARILI"
    )

final_validation_check_df = pd.DataFrame(
    final_validation_checks
)

assert len(final_selected_models) == 6

print("\n6/6 model dogrulama kontrolunu gecti.")


# ================================================================
# 9. KRONOLOJIK VERI KONTROLU
# ================================================================

print("\n" + "=" * 70)
print("KRONOLOJIK VERI KONTROLU")
print("=" * 70)

final_period_rows = []

for asset in FINAL_ASSETS:

    tr, _, _ = final_prepare_asset(
        train_data,
        asset
    )

    va, _, _ = final_prepare_asset(
        validation_data,
        asset
    )

    te, _, _ = final_prepare_asset(
        test_data,
        asset
    )

    assert tr["date"].max() < va["date"].min()

    assert va["date"].max() < te["date"].min()

    assert not set(tr["date"]).intersection(
        set(te["date"])
    )

    assert not set(va["date"]).intersection(
        set(te["date"])
    )

    final_period_rows.append({
        "asset": asset,
        "train_start": tr["date"].min(),
        "train_end": tr["date"].max(),
        "validation_start": va["date"].min(),
        "validation_end": va["date"].max(),
        "test_start": te["date"].min(),
        "test_end": te["date"].max(),
        "train_samples": len(tr),
        "validation_samples": len(va),
        "test_samples": len(te)
    })

    print(
        f"{asset:10s} | "
        f"Test kaydi: {len(te):5d} | "
        f"{te['date'].min().date()} - "
        f"{te['date'].max().date()} | "
        "BASARILI"
    )

final_period_df = pd.DataFrame(
    final_period_rows
)

print("\nKronolojik veri ayrimi: BASARILI")


# ================================================================
# 10. TEMEL TAHMIN MODELLERI
# ================================================================

def final_baseline_predictions(
    y_train,
    test_asset
):

    classes, counts = np.unique(
        y_train,
        return_counts=True
    )

    majority_class = classes[
        np.argmax(counts)
    ]

    n = len(test_asset)

    persistence = np.sign(
        test_asset["return_1"].to_numpy(
            dtype=float
        )
    ).astype(int)

    return {
        "Train Majority": np.full(
            n,
            majority_class,
            dtype=int
        ),
        "Always Up": np.ones(
            n,
            dtype=int
        ),
        "Always Down": np.full(
            n,
            -1,
            dtype=int
        ),
        "Always Flat": np.zeros(
            n,
            dtype=int
        ),
        "Persistence": persistence
    }


# ================================================================
# 11. NIHAI TEST
# ================================================================

final_results = []
final_predictions = []
final_class_reports = []
final_baseline_results = []

final_confusion_matrices = {}
final_test_predictions = {}

for asset in FINAL_ASSETS:

    asset_start = time.time()

    algorithm = FINAL_EXPECTED_MODELS[asset]

    model = final_selected_models[asset]

    input_mode = final_model_input_modes[asset]

    print("\n" + "=" * 70)
    print(
        f"{asset.upper()} - "
        f"{algorithm.upper()} TEST EDILIYOR"
    )
    print("=" * 70)

    train_asset, X_train, y_train = (
        final_prepare_asset(
            train_data,
            asset
        )
    )

    test_asset, X_test, y_test = (
        final_prepare_asset(
            test_data,
            asset
        )
    )

    locked_row = final_locked_df.loc[
        final_locked_df["asset"] == asset
    ].iloc[0]

    # Yeni egitim veya parametre optimizasyonu yok.
    y_pred = final_predict(
        model,
        algorithm,
        asset,
        X_test,
        input_mode
    )

    test_scores = final_metrics(
        y_test,
        y_pred
    )

    final_test_predictions[asset] = y_pred

    # Temel tahmin modelleri.
    baseline_predictions = (
        final_baseline_predictions(
            y_train,
            test_asset
        )
    )

    asset_baselines = []

    for baseline_name, baseline_pred in (
        baseline_predictions.items()
    ):

        baseline_scores = final_metrics(
            y_test,
            baseline_pred
        )

        row = {
            "asset": asset,
            "baseline": baseline_name,
            "test_samples": len(y_test),
            **baseline_scores
        }

        asset_baselines.append(row)
        final_baseline_results.append(row)

    baseline_df = pd.DataFrame(
        asset_baselines
    )

    strongest = baseline_df.sort_values(
        ["macro_f1", "balanced_accuracy", "accuracy"],
        ascending=False
    ).iloc[0]

    majority = baseline_df.loc[
        baseline_df["baseline"] == "Train Majority"
    ].iloc[0]

    persistence = baseline_df.loc[
        baseline_df["baseline"] == "Persistence"
    ].iloc[0]

    # Confusion Matrix.
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=FINAL_CLASSES
    )

    final_confusion_matrices[asset] = cm

    assert cm.sum() == len(y_test)

    # Sinif bazinda performans.
    report = classification_report(
        y_test,
        y_pred,
        labels=FINAL_CLASSES,
        target_names=FINAL_CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    for class_name in FINAL_CLASS_NAMES:

        final_class_reports.append({
            "asset": asset,
            "algorithm": algorithm,
            "class_name": class_name,
            **report[class_name]
        })

    # Genel model sonuclari.
    final_results.append({

        "asset": asset,
        "algorithm": algorithm,

        "train_samples": len(y_train),
        "test_samples": len(y_test),

        "validation_accuracy":
            locked_row["validation_accuracy"],

        "validation_balanced_accuracy":
            locked_row["validation_balanced_accuracy"],

        "validation_macro_f1":
            locked_row["validation_macro_f1"],

        "test_accuracy":
            test_scores["accuracy"],

        "test_balanced_accuracy":
            test_scores["balanced_accuracy"],

        "test_macro_f1":
            test_scores["macro_f1"],

        "accuracy_change_pp": 100 * (
            test_scores["accuracy"]
            - locked_row["validation_accuracy"]
        ),

        "macro_f1_change": (
            test_scores["macro_f1"]
            - locked_row["validation_macro_f1"]
        ),

        "majority_accuracy":
            majority["accuracy"],

        "majority_macro_f1":
            majority["macro_f1"],

        "persistence_macro_f1":
            persistence["macro_f1"],

        "strongest_baseline":
            strongest["baseline"],

        "strongest_baseline_macro_f1":
            strongest["macro_f1"],

        "strongest_baseline_f1_gain": (
            test_scores["macro_f1"]
            - strongest["macro_f1"]
        ),

        "beats_strongest_baseline": (
            test_scores["macro_f1"]
            > strongest["macro_f1"]
        ),

        "beats_majority_accuracy": (
            test_scores["accuracy"]
            > majority["accuracy"]
        ),

        "correct_predictions":
            int(np.sum(y_test == y_pred)),

        "incorrect_predictions":
            int(np.sum(y_test != y_pred)),

        "test_seconds":
            time.time() - asset_start
    })

    # Tahmin kayitlari.
    prediction_df = pd.DataFrame({
        "date": test_asset["date"].to_numpy(),
        "asset": asset,
        "algorithm": algorithm,
        "actual": y_test,
        "predicted": y_pred,
        "correct": y_test == y_pred,
        "majority_prediction":
            baseline_predictions["Train Majority"],
        "persistence_prediction":
            baseline_predictions["Persistence"]
    })

    final_predictions.append(
        prediction_df
    )

    print(f"Test kaydi: {len(y_test)}")

    print(
        f"Dogrulama Macro F1: "
        f"{locked_row['validation_macro_f1']:.4f}"
    )

    print(
        f"Test Accuracy: "
        f"{test_scores['accuracy']:.4f}"
    )

    print(
        f"Test Balanced Accuracy: "
        f"{test_scores['balanced_accuracy']:.4f}"
    )

    print(
        f"Test Macro F1: "
        f"{test_scores['macro_f1']:.4f}"
    )

    print(
        f"En guclu temel model: "
        f"{strongest['baseline']}"
    )

    print(
        f"Temel model Macro F1: "
        f"{strongest['macro_f1']:.4f}"
    )

    print(
        f"Macro F1 kazanci: "
        f"{test_scores['macro_f1'] - strongest['macro_f1']:+.4f}"
    )

    print("Test kontrolu: BASARILI")


# ================================================================
# 12. SONUC TABLOLARI
# ================================================================

final_results_df = pd.DataFrame(
    final_results
)

final_predictions_df = pd.concat(
    final_predictions,
    ignore_index=True
)

final_class_report_df = pd.DataFrame(
    final_class_reports
)

final_baselines_df = pd.DataFrame(
    final_baseline_results
)

print("\nNIHAI TEST SONUCLARI")

display(
    final_results_df[
        [
            "asset",
            "algorithm",
            "test_samples",
            "test_accuracy",
            "test_balanced_accuracy",
            "test_macro_f1",
            "correct_predictions",
            "incorrect_predictions"
        ]
    ].round(4)
)

print("\nDOGRULAMA - TEST KARSILASTIRMASI")

display(
    final_results_df[
        [
            "asset",
            "algorithm",
            "validation_accuracy",
            "test_accuracy",
            "accuracy_change_pp",
            "validation_macro_f1",
            "test_macro_f1",
            "macro_f1_change"
        ]
    ].round(4)
)

print("\nEN GUCLU TEMEL MODEL KARSILASTIRMASI")

display(
    final_results_df[
        [
            "asset",
            "algorithm",
            "test_macro_f1",
            "strongest_baseline",
            "strongest_baseline_macro_f1",
            "strongest_baseline_f1_gain",
            "beats_strongest_baseline"
        ]
    ].round(4)
)

print("\nSINIF BAZINDA TEST PERFORMANSI")

display(
    final_class_report_df.round(4)
)

print("\nTUM TEMEL MODEL SONUCLARI")

display(
    final_baselines_df.round(4)
)


# ================================================================
# 13. GRAFIK YARDIMCI FONKSIYONU
# ================================================================

final_graph_files = []

def final_save_graph(fig, filename):

    path = FINAL_TEST_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    final_graph_files.append(path)

    plt.show()
    plt.close(fig)


final_names = [
    FINAL_ASSET_NAMES[a]
    for a in final_results_df["asset"]
]

x = np.arange(len(final_names))


# ================================================================
# GRAFIK 1 - DOGRULAMA VE TEST MACRO F1
# ================================================================

fig, ax = plt.subplots(
    figsize=(14, 6)
)

width = 0.35

bars1 = ax.bar(
    x - width / 2,
    final_results_df["validation_macro_f1"],
    width,
    label="Dogrulama",
    color="#356b99"
)

bars2 = ax.bar(
    x + width / 2,
    final_results_df["test_macro_f1"],
    width,
    label="Nihai Test",
    color="#0f766e"
)

ax.bar_label(bars1, fmt="%.3f", padding=3)
ax.bar_label(bars2, fmt="%.3f", padding=3)

ax.set_xticks(x)
ax.set_xticklabels(final_names)

ax.set_ylim(0, 1)
ax.set_ylabel("Macro F1")

ax.set_title(
    "BorsaIQ - Dogrulama ve Nihai Test Performansi"
)

ax.legend()

final_save_graph(
    fig,
    "validation_vs_test_macro_f1.png"
)


# ================================================================
# GRAFIK 2 - DOGRULAMA VE TEST ACCURACY
# ================================================================

fig, ax = plt.subplots(
    figsize=(14, 6)
)

bars1 = ax.bar(
    x - width / 2,
    final_results_df["validation_accuracy"],
    width,
    label="Dogrulama",
    color="#356b99"
)

bars2 = ax.bar(
    x + width / 2,
    final_results_df["test_accuracy"],
    width,
    label="Nihai Test",
    color="#0f766e"
)

ax.bar_label(bars1, fmt="%.3f", padding=3)
ax.bar_label(bars2, fmt="%.3f", padding=3)

ax.set_xticks(x)
ax.set_xticklabels(final_names)

ax.set_ylim(0, 1)
ax.set_ylabel("Accuracy")

ax.set_title(
    "BorsaIQ - Dogrulama ve Test Accuracy"
)

ax.legend()

final_save_graph(
    fig,
    "validation_vs_test_accuracy.png"
)


# ================================================================
# GRAFIK 3 - CONFUSION MATRIX
# ================================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(18, 11)
)

for ax, asset in zip(
    axes.flat,
    FINAL_ASSETS
):

    sns.heatmap(
        final_confusion_matrices[asset],
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=FINAL_CLASS_NAMES,
        yticklabels=FINAL_CLASS_NAMES,
        ax=ax
    )

    ax.set_title(
        FINAL_ASSET_NAMES[asset]
        + " - "
        + FINAL_EXPECTED_MODELS[asset]
    )

    ax.set_xlabel("Tahmin edilen sinif")
    ax.set_ylabel("Gercek sinif")

fig.suptitle(
    "BorsaIQ - Nihai Test Confusion Matrix",
    fontsize=17
)

final_save_graph(
    fig,
    "final_test_confusion_matrices.png"
)


# ================================================================
# GRAFIK 4 - TEMEL MODEL KARSILASTIRMASI
# ================================================================

fig, ax = plt.subplots(
    figsize=(14, 6)
)

bars1 = ax.bar(
    x - width / 2,
    final_results_df["test_macro_f1"],
    width,
    label="Secilen model",
    color="#0f766e"
)

bars2 = ax.bar(
    x + width / 2,
    final_results_df[
        "strongest_baseline_macro_f1"
    ],
    width,
    label="En guclu temel model",
    color="#356b99"
)

ax.bar_label(bars1, fmt="%.3f", padding=3)
ax.bar_label(bars2, fmt="%.3f", padding=3)

ax.set_xticks(x)
ax.set_xticklabels(final_names)

ax.set_ylim(0, 1)
ax.set_ylabel("Macro F1")

ax.set_title(
    "BorsaIQ - Nihai Test Temel Model Karsilastirmasi"
)

ax.legend()

final_save_graph(
    fig,
    "final_test_baseline_comparison.png"
)


# ================================================================
# GRAFIK 5 - SINIF BAZINDA F1
# ================================================================

class_matrix = final_class_report_df.pivot(
    index="asset",
    columns="class_name",
    values="f1-score"
)

class_matrix = class_matrix.reindex(
    index=FINAL_ASSETS,
    columns=FINAL_CLASS_NAMES
)

fig, ax = plt.subplots(
    figsize=(10, 7)
)

sns.heatmap(
    class_matrix,
    annot=True,
    fmt=".4f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1,
    ax=ax
)

ax.set_yticklabels(
    [
        FINAL_ASSET_NAMES[a]
        for a in FINAL_ASSETS
    ],
    rotation=0
)

ax.set_title(
    "BorsaIQ - Nihai Test Sinif Bazinda F1"
)

ax.set_xlabel("Sinif")
ax.set_ylabel("Finansal varlik")

final_save_graph(
    fig,
    "final_test_class_f1.png"
)


# ================================================================
# GRAFIK 6 - COK METRIKLI PERFORMANS
# ================================================================

fig, ax = plt.subplots(
    figsize=(15, 6)
)

metric_width = 0.25

ax.bar(
    x - metric_width,
    final_results_df["test_accuracy"],
    metric_width,
    label="Accuracy",
    color="#356b99"
)

ax.bar(
    x,
    final_results_df["test_balanced_accuracy"],
    metric_width,
    label="Balanced Accuracy",
    color="#d97706"
)

ax.bar(
    x + metric_width,
    final_results_df["test_macro_f1"],
    metric_width,
    label="Macro F1",
    color="#0f766e"
)

ax.set_xticks(x)
ax.set_xticklabels(final_names)

ax.set_ylim(0, 1)

ax.set_title(
    "BorsaIQ - Nihai Test Cok Metrikli Performans"
)

ax.legend()

final_save_graph(
    fig,
    "final_test_multiple_metrics.png"
)


# ================================================================
# GRAFIK 7 - GENELLEME FARKI
# ================================================================

fig, ax = plt.subplots(
    figsize=(12, 6)
)

changes = final_results_df[
    "macro_f1_change"
].to_numpy()

colors = [
    "#15803d" if value >= 0
    else "#b91c1c"
    for value in changes
]

bars = ax.barh(
    final_names,
    changes,
    color=colors
)

ax.axvline(
    0,
    color="black",
    linewidth=1
)

ax.bar_label(
    bars,
    fmt="%+.4f",
    padding=5
)

ax.margins(x=0.2)

ax.set_xlabel(
    "Test Macro F1 - Dogrulama Macro F1"
)

ax.set_title(
    "BorsaIQ - Model Genelleme Farki"
)

final_save_graph(
    fig,
    "final_test_generalization_gap.png"
)


# ================================================================
# GRAFIK 8 - DOGRU VE YANLIS TAHMINLER
# ================================================================

fig, ax = plt.subplots(
    figsize=(13, 6)
)

ax.bar(
    final_names,
    final_results_df["correct_predictions"],
    label="Dogru tahmin",
    color="#0f766e"
)

ax.bar(
    final_names,
    final_results_df["incorrect_predictions"],
    bottom=final_results_df["correct_predictions"],
    label="Yanlis tahmin",
    color="#b91c1c"
)

ax.set_ylabel("Tahmin sayisi")

ax.set_title(
    "BorsaIQ - Dogru ve Yanlis Test Tahminleri"
)

ax.legend()

final_save_graph(
    fig,
    "final_test_correct_incorrect.png"
)


# ================================================================
# 14. GENEL ISTATISTIKLER
# ================================================================

total_test_samples = int(
    final_results_df["test_samples"].sum()
)

total_correct = int(
    final_results_df["correct_predictions"].sum()
)

total_incorrect = int(
    final_results_df["incorrect_predictions"].sum()
)

mean_test_accuracy = final_results_df[
    "test_accuracy"
].mean()

mean_test_balanced_accuracy = final_results_df[
    "test_balanced_accuracy"
].mean()

mean_test_macro_f1 = final_results_df[
    "test_macro_f1"
].mean()

mean_validation_macro_f1 = final_results_df[
    "validation_macro_f1"
].mean()

mean_macro_f1_change = (
    mean_test_macro_f1
    - mean_validation_macro_f1
)

strongest_baseline_wins = int(
    final_results_df[
        "beats_strongest_baseline"
    ].sum()
)

majority_accuracy_wins = int(
    final_results_df[
        "beats_majority_accuracy"
    ].sum()
)

flat_positive_f1 = int(
    (
        final_class_report_df.loc[
            final_class_report_df["class_name"] == "Sabit",
            "f1-score"
        ] > 0
    ).sum()
)

final_summary_df = pd.DataFrame([{

    "model_count": 6,

    "test_samples": total_test_samples,

    "correct_predictions": total_correct,

    "incorrect_predictions": total_incorrect,

    "mean_test_accuracy":
        mean_test_accuracy,

    "pooled_test_accuracy":
        total_correct / total_test_samples,

    "mean_test_balanced_accuracy":
        mean_test_balanced_accuracy,

    "mean_test_macro_f1":
        mean_test_macro_f1,

    "mean_validation_macro_f1":
        mean_validation_macro_f1,

    "mean_macro_f1_change":
        mean_macro_f1_change,

    "strongest_baseline_wins":
        strongest_baseline_wins,

    "majority_accuracy_wins":
        majority_accuracy_wins,

    "flat_positive_f1_models":
        flat_positive_f1,

    "model_selection_changed": False,

    "new_model_training": False
}])


# ================================================================
# 15. SON KONTROLLER
# ================================================================

assert len(final_results_df) == 6

assert len(final_baselines_df) == 30

assert len(final_class_report_df) == 18

assert len(final_predictions_df) == total_test_samples

assert (
    total_correct + total_incorrect
    == total_test_samples
)

assert final_results_df["asset"].is_unique

assert not final_predictions_df.duplicated(
    subset=["asset", "date"]
).any()

assert dict(
    zip(
        final_results_df["asset"],
        final_results_df["algorithm"]
    )
) == FINAL_EXPECTED_MODELS

for metric in [
    "test_accuracy",
    "test_balanced_accuracy",
    "test_macro_f1"
]:

    assert final_results_df[
        metric
    ].between(0, 1).all()

assert len(final_graph_files) == 8

assert all(
    path.exists()
    for path in final_graph_files
)


# ================================================================
# 16. CSV DOSYALARINI KAYDET
# ================================================================

final_report_files = {

    "final_test_results.csv":
        final_results_df,

    "final_test_predictions.csv":
        final_predictions_df,

    "final_test_classification_report.csv":
        final_class_report_df,

    "final_test_baselines.csv":
        final_baselines_df,

    "final_test_data_periods.csv":
        final_period_df,

    "final_test_validation_checks.csv":
        final_validation_check_df,

    "final_test_summary.csv":
        final_summary_df
}

print("\nRAPORLAR KAYDEDILIYOR")

for filename, dataframe in (
    final_report_files.items()
):

    path = FINAL_TEST_DIR / filename

    dataframe.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    assert path.exists()

    print(f"Kaydedildi: {filename}")


# ================================================================
# 17. ASAMA 8.5 GENEL OZETI
# ================================================================

elapsed = time.time() - start_time

print("\n" + "=" * 70)
print("BORSAIQ - ASAMA 8.5 GENEL OZETI")
print("=" * 70)

print("Test edilen model: 6")
print("Finansal varlik: 6")

print(
    "Toplam test kaydi:",
    total_test_samples
)

print(
    "Toplam dogru tahmin:",
    total_correct
)

print(
    "Toplam yanlis tahmin:",
    total_incorrect
)

print(
    "Ortalama Test Accuracy (%):",
    round(mean_test_accuracy * 100, 4)
)

print(
    "Birlesik Test Accuracy (%):",
    round(
        total_correct
        / total_test_samples
        * 100,
        4
    )
)

print(
    "Ortalama Test Balanced Accuracy (%):",
    round(
        mean_test_balanced_accuracy * 100,
        4
    )
)

print(
    "Ortalama Dogrulama Macro F1:",
    round(mean_validation_macro_f1, 4)
)

print(
    "Ortalama Test Macro F1:",
    round(mean_test_macro_f1, 4)
)

print(
    "Macro F1 genelleme farki:",
    round(mean_macro_f1_change, 4)
)

print(
    "En guclu temel modeli gecen:",
    f"{strongest_baseline_wins} / 6"
)

print(
    "Accuracy ile cogunluk modelini gecen:",
    f"{majority_accuracy_wins} / 6"
)

print(
    "Sabit sinifinda pozitif F1:",
    f"{flat_positive_f1} / 6"
)

print("\nVARLIK BAZINDA NIHAI SONUCLAR")

for _, row in final_results_df.iterrows():

    print(
        f"{row['asset']:10s} | "
        f"{row['algorithm']:20s} | "
        f"Accuracy: {row['test_accuracy']:.4f} | "
        f"Macro F1: {row['test_macro_f1']:.4f}"
    )

print(
    "\nOlusturulan CSV:",
    len(final_report_files)
)

print(
    "Olusturulan grafik:",
    len(final_graph_files)
)

print(
    "Toplam islem suresi (saniye):",
    round(elapsed, 2)
)

print("Yeni model egitimi: Yapilmadi")
print("Model parametreleri: Degistirilmedi")
print("Model secimi: Degistirilmedi")
print("Test verisi: Nihai degerlendirmede kullanildi")

print(
    "Rapor klasoru:",
    FINAL_TEST_DIR
)

print("\nTum kontroller: BASARILI")
print("ASAMA 8.5 - NIHAI TEST TAMAMLANDI.")
print("PROJE ILERLEMESI: %78.3")
print("SIRADAKI: ASAMA 8.6 - MODEL KAYDETME")

# %% Cell 63
print("TEST DEGISKENLERI")
print("=" * 60)

for name, obj in list(globals().items()):
    if "test" in name.lower() and isinstance(obj, pd.DataFrame):
        print(f"{name}: {obj.shape}")

print("\nKAYDEDILMIS VERI DOSYALARI")
print("=" * 60)

from pathlib import Path

for path in Path(
    "/content/drive/MyDrive/BorsaIQ/data/processed"
).rglob("*.csv"):
    print(path.name)

# %% Cell 64
print("=" * 60)
print("TEST VERISI AYRINTILI KONTROL")
print("=" * 60)

for name in ["test", "cluster_test", "test_asset"]:

    df = globals()[name]

    print(f"\nDegisken: {name}")
    print(f"Boyut: {df.shape}")

    if "asset" in df.columns:
        print("\nVarlik dagilimi:")
        print(df["asset"].value_counts())

    if "date" in df.columns:
        print("\nTarih araligi:")
        print("Baslangic:", df["date"].min())
        print("Bitis:", df["date"].max())

    print(
        "Hedef sutunu mevcut:",
        "target_direction_1" in df.columns
    )

print("\nEGITIM VE DOGRULAMA TARIHLERI")

for asset in sorted(train_data["asset"].unique()):

    print(
        asset,
        "| Egitim bitis:",
        train_data.loc[
            train_data["asset"] == asset, "date"
        ].max(),
        "| Dogrulama bitis:",
        validation_data.loc[
            validation_data["asset"] == asset, "date"
        ].max()
    )

# %% Cell 65
# ================================================================
# BORSAIQ - ASAMA 8.5 TEST VERISI BAGLANTISI
# ================================================================

test_data = cluster_test.copy()

test_data["date"] = pd.to_datetime(test_data["date"])

test_data = test_data.sort_values(
    ["asset", "date"]
).reset_index(drop=True)

assert set(test_data["asset"].unique()) == set(
    train_data["asset"].unique()
)

assert not test_data.duplicated(
    ["asset", "date"]
).any()

assert "target_direction_1" in test_data.columns

print("=" * 65)
print("TEST VERISI BAGLANTI KONTROLU")
print("=" * 65)

for asset in sorted(test_data["asset"].unique()):

    val_end = pd.to_datetime(
        validation_data.loc[
            validation_data["asset"] == asset,
            "date"
        ]
    ).max()

    asset_test = test_data.loc[
        test_data["asset"] == asset
    ]

    test_start = asset_test["date"].min()
    test_end = asset_test["date"].max()

    assert test_start > val_end, (
        f"{asset}: Dogrulama ve test tarihleri cakisiyor!"
    )

    print(f"\nVarlik: {asset}")
    print("Test kaydi:", len(asset_test))
    print("Dogrulama bitis:", val_end.date())
    print("Test baslangic:", test_start.date())
    print("Test bitis:", test_end.date())
    print("Kronolojik kontrol: BASARILI")

print("\nToplam test kaydi:", len(test_data))
print("Test veri seti boyutu:", test_data.shape)
print("TEST VERISI BAGLANTISI BASARILI")
