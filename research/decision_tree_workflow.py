# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 41

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# 1. Rapor klasörü

TREE_REPORTS = ROOT / "reports" / "decision_trees"

TREE_REPORTS.mkdir(
    parents=True,
    exist_ok=True
)

# 2. Kullanılacak özellikler

tree_features = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

tree_target = "target_direction_1"

class_names = {
    -1: "Dusus",
     0: "Degisim_Yok",
     1: "Yukselis"
}

tree_datasets = {}
tree_summary_rows = []
tree_threshold_rows = []

# 3. Varlık bazında veri hazırlığı

for asset, matrices in cluster_matrices.items():

    train = matrices["train_data"].copy()

    validation = matrices[
        "validation_data"
    ].copy()

    required_columns = (
        ["date"] + tree_features + [tree_target]
    )

    train = train[required_columns].copy()

    validation = validation[
        required_columns
    ].copy()

    train = train.replace(
        [np.inf, -np.inf], np.nan
    ).dropna().sort_values("date")

    validation = validation.replace(
        [np.inf, -np.inf], np.nan
    ).dropna().sort_values("date")

    X_train = train[tree_features].copy()

    X_validation = validation[
        tree_features
    ].copy()

    y_train = train[tree_target].astype(int)

    y_validation = validation[
        tree_target
    ].astype(int)

    # 4. Kronolojik ayrım kontrolleri

    assert train["date"].max() < (
        validation["date"].min()
    )

    assert set(y_train.unique()).issubset(
        {-1, 0, 1}
    )

    assert set(y_validation.unique()).issubset(
        {-1, 0, 1}
    )

    # 5. ID3 için kategorik dönüşüm
    # Eşikler yalnızca eğitimden hesaplanır.

    X_train_cat = pd.DataFrame(
        index=X_train.index
    )

    X_validation_cat = pd.DataFrame(
        index=X_validation.index
    )

    thresholds = {}

    for feature in tree_features:

        q1 = X_train[feature].quantile(1 / 3)

        q2 = X_train[feature].quantile(2 / 3)

        thresholds[feature] = (q1, q2)

        for source, destination in [
            (X_train, X_train_cat),
            (X_validation, X_validation_cat)
        ]:

            destination[feature] = np.select(
                [
                    source[feature] <= q1,
                    source[feature] <= q2
                ],
                [
                    "Dusuk",
                    "Orta"
                ],
                default="Yuksek"
            )

        tree_threshold_rows.append({
            "asset": asset,
            "feature": feature,
            "lower_threshold": q1,
            "upper_threshold": q2
        })

    # 6. Hazırlanan veri setlerini sakla

    tree_datasets[asset] = {
        "X_train": X_train.reset_index(drop=True),

        "X_validation": X_validation.reset_index(
            drop=True
        ),

        "X_train_cat": X_train_cat.reset_index(
            drop=True
        ),

        "X_validation_cat": (
            X_validation_cat.reset_index(drop=True)
        ),

        "y_train": y_train.reset_index(drop=True),

        "y_validation": y_validation.reset_index(
            drop=True
        ),

        "train_dates": train["date"].reset_index(
            drop=True
        ),

        "validation_dates": validation[
            "date"
        ].reset_index(drop=True),

        "thresholds": thresholds
    }

    # 7. Sınıf dağılımları

    for split, target in [
        ("train", y_train),
        ("validation", y_validation)
    ]:

        tree_summary_rows.append({
            "asset": asset,
            "split": split,
            "records": len(target),
            "features": len(tree_features),

            "down": (target == -1).sum(),
            "flat": (target == 0).sum(),
            "up": (target == 1).sum(),

            "down_pct": (target == -1).mean() * 100,
            "flat_pct": (target == 0).mean() * 100,
            "up_pct": (target == 1).mean() * 100,

            "majority_baseline": (
                target.value_counts(
                    normalize=True
                ).max() * 100
            )
        })


# 8. Sonuç tabloları

tree_summary = pd.DataFrame(
    tree_summary_rows
)

tree_thresholds = pd.DataFrame(
    tree_threshold_rows
)

print("KARAR AĞACI VERİ HAZIRLIĞI")

display(tree_summary.round(4))

print("\nID3 KATEGORİ EŞİKLERİ")

display(tree_thresholds.round(4))

print("\nALTIN - SAYISAL ÖZELLİKLER")

display(
    tree_datasets["gold"]["X_train"]
    .head(10).round(4)
)

print("\nALTIN - ID3 KATEGORİK ÖZELLİKLER")

display(
    tree_datasets["gold"]["X_train_cat"]
    .head(10)
)


# 9. Sınıf dağılımı grafikleri

fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 5)
)

for ax, split in zip(
    axes,
    ["train", "validation"]
):

    subset = tree_summary[
        tree_summary["split"] == split
    ].set_index("asset")

    subset[
        ["down_pct", "flat_pct", "up_pct"]
    ].plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=[
            "#dc2626",
            "#9ca3af",
            "#16a34a"
        ],
        rot=0
    )

    ax.set_title(
        "Egitim Sinif Dagilimi"
        if split == "train"
        else "Dogrulama Sinif Dagilimi"
    )

    ax.set_ylabel("Sinif orani (%)")
    ax.set_xlabel("Varlik")
    ax.set_ylim(0, 100)

    ax.legend([
        "Dusus",
        "Degisim Yok",
        "Yukselis"
    ])

    ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS / "class_distribution.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 10. Raporları kaydet

tree_summary.to_csv(
    TREE_REPORTS / "dataset_summary.csv",
    index=False
)

tree_thresholds.to_csv(
    TREE_REPORTS / "id3_thresholds.csv",
    index=False
)


# 11. Son kontroller

assert len(tree_datasets) == 6

assert len(tree_thresholds) == 48

for asset, dataset in tree_datasets.items():

    for split in ["train", "validation"]:

        X = dataset[f"X_{split}"]

        X_cat = dataset[f"X_{split}_cat"]

        y = dataset[f"y_{split}"]

        assert len(X) == len(y)

        assert len(X_cat) == len(y)

        assert X.shape[1] == 8

        assert not X.isna().any().any()

        assert not X_cat.isna().any().any()

        assert np.isfinite(
            X.to_numpy()
        ).all()

        for column in X_cat.columns:

            assert set(
                X_cat[column].unique()
            ).issubset({
                "Dusuk", "Orta", "Yuksek"
            })


print("\nKARAR AĞACI HAZIRLIK ÖZETİ")

print("Toplam varlık:", len(tree_datasets))

print("Özellik sayısı:", len(tree_features))

print("Hedef sınıflar:", class_names)

print(
    "Eğitim kayıtları:",
    tree_summary.loc[
        tree_summary["split"] == "train",
        "records"
    ].sum()
)

print(
    "Doğrulama kayıtları:",
    tree_summary.loc[
        tree_summary["split"] == "validation",
        "records"
    ].sum()
)

print("Test verisi: Kullanılmadı")

print("Rapor klasörü:", TREE_REPORTS)

print("\nVeri hazırlığı kontrolleri: BAŞARILI")

print("KARAR AĞACI VERİ HAZIRLIĞI TAMAMLANDI.")

# %% Cell 46
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==================================================
# ASAMA 6.6 - KARAR AGACLARI GENEL KARSILASTIRMASI
# ==================================================

algorithms = {
    "ID3": id3_results,
    "C4.5": c45_results,
    "Gini": gini_results,
    "Twoing": twoing_results
}

metrics = [
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_macro_f1"
]

# 1. Sonuclari birlestir

all_tree_rows = []

for algorithm, results in algorithms.items():

    subset = results[
        [
            "asset",
            "root_feature",
            "selected_depth",
            "nodes",
            "leaves",
            "train_accuracy",
            "validation_accuracy",
            "validation_balanced_accuracy",
            "validation_macro_f1",
            "baseline_accuracy",
            "baseline_balanced_accuracy",
            "baseline_macro_f1",
            "training_seconds"
        ]
    ].copy()

    subset.insert(1, "algorithm", algorithm)

    all_tree_rows.append(subset)

all_tree_results = pd.concat(
    all_tree_rows,
    ignore_index=True
)

assert len(all_tree_results) == 24

assert not all_tree_results.duplicated(
    ["asset", "algorithm"]
).any()

assert all_tree_results[metrics].notna().all().all()

print("TUM KARAR AGACI SONUCLARI")

display(all_tree_results.round(4))


# 2. Temel model tutarlilik kontrolu

baseline_columns = [
    "baseline_accuracy",
    "baseline_balanced_accuracy",
    "baseline_macro_f1"
]

for column in baseline_columns:

    differences = all_tree_results.groupby(
        "asset"
    )[column].agg(
        lambda x: x.max() - x.min()
    )

    assert (differences < 1e-8).all(), (
        f"Temel model uyumsuzlugu: {column}"
    )

baseline_results = all_tree_results[
    ["asset"] + baseline_columns
].drop_duplicates("asset")

print("Temel model tutarlilik kontrolu: BASARILI")


# 3. Algoritma genel performanslari

algorithm_summary = all_tree_results.groupby(
    "algorithm"
).agg(
    mean_accuracy=("validation_accuracy", "mean"),

    mean_balanced_accuracy=(
        "validation_balanced_accuracy", "mean"
    ),

    mean_macro_f1=(
        "validation_macro_f1", "mean"
    ),

    mean_depth=("selected_depth", "mean"),

    mean_nodes=("nodes", "mean"),

    total_training_seconds=(
        "training_seconds", "sum"
    )
).reset_index()

algorithm_summary = algorithm_summary.sort_values(
    "mean_macro_f1",
    ascending=False
).reset_index(drop=True)

algorithm_summary.insert(
    0,
    "rank",
    np.arange(1, len(algorithm_summary) + 1)
)

print("\nALGORITMA GENEL SIRALAMASI")

display(algorithm_summary.round(4))


# 4. Varlik bazinda en iyi algoritmalar

best_indices = all_tree_results.groupby(
    "asset"
)["validation_macro_f1"].idxmax()

best_tree_by_asset = all_tree_results.loc[
    best_indices
].sort_values("asset").reset_index(drop=True)

print("\nVARLIK BAZINDA EN IYI KARAR AGACLARI")

display(
    best_tree_by_asset[
        [
            "asset",
            "algorithm",
            "root_feature",
            "selected_depth",
            "validation_accuracy",
            "validation_balanced_accuracy",
            "validation_macro_f1"
        ]
    ].round(4)
)


# 5. Macro F1 karsilastirma tablosu

macro_f1_table = all_tree_results.pivot(
    index="asset",
    columns="algorithm",
    values="validation_macro_f1"
)

macro_f1_table = macro_f1_table[
    ["ID3", "C4.5", "Gini", "Twoing"]
]

macro_f1_table.insert(
    0,
    "Baseline",
    baseline_results.set_index(
        "asset"
    )["baseline_macro_f1"]
)

print("\nMACRO F1 KARSILASTIRMASI")

display(macro_f1_table.round(4))


# 6. Accuracy karsilastirma tablosu

accuracy_table = all_tree_results.pivot(
    index="asset",
    columns="algorithm",
    values="validation_accuracy"
)

accuracy_table = accuracy_table[
    ["ID3", "C4.5", "Gini", "Twoing"]
]

accuracy_table.insert(
    0,
    "Baseline",
    baseline_results.set_index(
        "asset"
    )["baseline_accuracy"]
)

print("\nACCURACY KARSILASTIRMASI")

display(accuracy_table.round(4))


# 7. Balanced Accuracy karsilastirmasi

balanced_table = all_tree_results.pivot(
    index="asset",
    columns="algorithm",
    values="validation_balanced_accuracy"
)

balanced_table = balanced_table[
    ["ID3", "C4.5", "Gini", "Twoing"]
]

balanced_table.insert(
    0,
    "Baseline",
    baseline_results.set_index(
        "asset"
    )["baseline_balanced_accuracy"]
)

print("\nBALANCED ACCURACY KARSILASTIRMASI")

display(balanced_table.round(4))


# 8. Kok dugum ozelliklerinin kullanim sikligi

root_feature_summary = pd.crosstab(
    all_tree_results["root_feature"],
    all_tree_results["algorithm"]
)

root_feature_summary["total"] = (
    root_feature_summary.sum(axis=1)
)

root_feature_summary = (
    root_feature_summary.sort_values(
        "total",
        ascending=False
    )
)

print("\nKOK DUGUM OZELLIK ANALIZI")

display(root_feature_summary)


# 9. Temel modeli gecme analizi

all_tree_results["macro_f1_gain"] = (
    all_tree_results["validation_macro_f1"]
    - all_tree_results["baseline_macro_f1"]
)

all_tree_results["accuracy_gain_pp"] = (
    all_tree_results["validation_accuracy"]
    - all_tree_results["baseline_accuracy"]
) * 100

baseline_comparison = all_tree_results.groupby(
    "algorithm"
).agg(
    macro_f1_wins=(
        "macro_f1_gain",
        lambda x: int((x > 0).sum())
    ),

    accuracy_wins=(
        "accuracy_gain_pp",
        lambda x: int((x > 0).sum())
    ),

    mean_macro_f1_gain=(
        "macro_f1_gain", "mean"
    ),

    mean_accuracy_gain_pp=(
        "accuracy_gain_pp", "mean"
    )
).reset_index()

print("\nTEMEL MODELI GECME ANALIZI")

display(baseline_comparison.round(4))


# 10. Genel performans grafikleri

fig, axes = plt.subplots(
    3, 1,
    figsize=(16, 16)
)

for ax, table, title in zip(
    axes,
    [
        accuracy_table,
        balanced_table,
        macro_f1_table
    ],
    [
        "Accuracy Karsilastirmasi",
        "Balanced Accuracy Karsilastirmasi",
        "Macro F1 Karsilastirmasi"
    ]
):

    table.plot(
        kind="bar",
        ax=ax,
        rot=0,
        width=0.8
    )

    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Varlik")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Algoritma")

fig.suptitle(
    "BorsaIQ - Karar Agaclari Genel Karsilastirmasi",
    fontsize=17
)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS / "all_trees_comparison.png",
    dpi=160,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 11. Ortalama algoritma performanslari

fig, ax = plt.subplots(figsize=(12, 6))

algorithm_summary.set_index("algorithm")[
    [
        "mean_accuracy",
        "mean_balanced_accuracy",
        "mean_macro_f1"
    ]
].plot(
    kind="bar",
    ax=ax,
    rot=0
)

ax.set_title("Ortalama Algoritma Performanslari")

ax.set_ylabel("Performans")

ax.set_ylim(0, 1)

ax.legend([
    "Accuracy",
    "Balanced Accuracy",
    "Macro F1"
])

ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS / "tree_algorithm_ranking.png",
    dpi=160,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 12. Macro F1 isi haritasi

fig, ax = plt.subplots(figsize=(10, 6))

matrix = macro_f1_table.to_numpy()

image = ax.imshow(
    matrix,
    cmap="YlGnBu",
    aspect="auto",
    vmin=0,
    vmax=1
)

ax.set_xticks(
    np.arange(len(macro_f1_table.columns))
)

ax.set_xticklabels(macro_f1_table.columns)

ax.set_yticks(
    np.arange(len(macro_f1_table.index))
)

ax.set_yticklabels(
    macro_f1_table.index.str.upper()
)

for i in range(matrix.shape[0]):

    for j in range(matrix.shape[1]):

        ax.text(
            j, i,
            f"{matrix[i, j]:.4f}",
            ha="center",
            va="center",
            color="black"
        )

ax.set_title("Karar Agaclari - Macro F1 Isi Haritasi")

fig.colorbar(image, ax=ax)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS / "tree_macro_f1_heatmap.png",
    dpi=160,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 13. Kok dugum ozellik grafigi

fig, ax = plt.subplots(figsize=(11, 6))

root_feature_summary["total"].sort_values().plot(
    kind="barh",
    ax=ax
)

ax.set_title("Kok Dugumde Secilen Ozellikler")

ax.set_xlabel("Secilme Sayisi")

ax.grid(axis="x", alpha=0.25)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS / "tree_root_features.png",
    dpi=160,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 14. Raporlari kaydet

final_tree_reports = {
    "all_tree_results.csv": all_tree_results,

    "algorithm_summary.csv": algorithm_summary,

    "best_tree_by_asset.csv": best_tree_by_asset,

    "macro_f1_comparison.csv": (
        macro_f1_table.reset_index()
    ),

    "accuracy_comparison.csv": (
        accuracy_table.reset_index()
    ),

    "balanced_accuracy_comparison.csv": (
        balanced_table.reset_index()
    ),

    "root_feature_summary.csv": (
        root_feature_summary.reset_index()
    ),

    "baseline_comparison.csv": baseline_comparison
}

for filename, dataframe in final_tree_reports.items():

    dataframe.to_csv(
        TREE_REPORTS / filename,
        index=False
    )

    assert (TREE_REPORTS / filename).exists()


# 15. Genel ozet

print("\n" + "=" * 60)

print("BORSAIQ - ASAMA 6 FINAL RAPORU")

print("=" * 60)

print("Tamamlanan algoritma:", len(algorithms))

print("Secilen model:", len(all_tree_results))

print("Toplam denenmis model:", 4 * 6 * 6)

print("Analiz edilen varlik:", 6)

print(
    "En iyi genel algoritma:",
    algorithm_summary.iloc[0]["algorithm"]
)

print(
    "En iyi ortalama Macro F1:",
    round(
        algorithm_summary.iloc[0]["mean_macro_f1"],
        4
    )
)

print(
    "Temel modeli Macro F1 ile gecen model:",
    int(
        (all_tree_results["macro_f1_gain"] > 0).sum()
    ),
    "/ 24"
)

print(
    "En sik secilen kok ozellik:",
    root_feature_summary.index[0]
)

print("Olusturulan final CSV:", len(final_tree_reports))

print("Olusturulan final grafik: 4")

print("Test verisi: Kullanilmadi")

print("Rapor klasoru:", TREE_REPORTS)

print("\nTum kontroller: BASARILI")

print("ASAMA 6 - KARAR AGACLARI TAMAMLANDI.")
