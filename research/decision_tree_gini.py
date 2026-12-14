# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 44
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter
from time import perf_counter
from sklearn.metrics import confusion_matrix

# 1. Gini hesaplaması

def gini_impurity(counts):

    counts = np.asarray(counts, dtype=float)

    total = counts.sum(
        axis=-1,
        keepdims=True
    )

    probabilities = np.divide(
        counts,
        total,
        out=np.zeros_like(counts),
        where=total > 0
    )

    return np.where(
        total.squeeze(-1) > 0,
        1 - np.sum(
            probabilities ** 2,
            axis=-1
        ),
        0.0
    )


# 2. En iyi Gini eşiği

def gini_best_threshold(x, y, min_leaf=5):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)

    n = len(y)

    if n < 2 * min_leaf:
        return None

    order = np.argsort(x, kind="stable")

    xs = x[order]
    ys = y[order]

    encoded = np.eye(3)[ys + 1]

    cumulative = np.cumsum(
        encoded,
        axis=0
    )

    total = cumulative[-1]

    positions = np.arange(1, n)

    valid = (
        (xs[:-1] < xs[1:])
        & (positions >= min_leaf)
        & (n - positions >= min_leaf)
    )

    if not valid.any():
        return None

    left_counts = cumulative[:-1][valid]

    right_counts = total - left_counts

    left_sizes = positions[valid]

    right_sizes = n - left_sizes

    left_weight = left_sizes / n

    right_weight = right_sizes / n

    parent_gini = gini_impurity(total)

    left_gini = gini_impurity(left_counts)

    right_gini = gini_impurity(right_counts)

    weighted_gini = (
        left_weight * left_gini
        + right_weight * right_gini
    )

    gains = parent_gini - weighted_gini

    thresholds = (
        xs[:-1][valid]
        + xs[1:][valid]
    ) / 2

    best = int(np.argmax(gains))

    return {
        "threshold": float(thresholds[best]),
        "parent_gini": float(parent_gini),
        "left_gini": float(left_gini[best]),
        "right_gini": float(right_gini[best]),
        "weighted_gini": float(
            weighted_gini[best]
        ),
        "gain": float(gains[best])
    }


# 3. Gini karar ağacı

class GiniClassifier(C45Classifier):

    def _build_tree(self, X, y, depth):

        counts = np.bincount(
            y + 1,
            minlength=3
        )

        majority = int(
            np.argmax(counts) - 1
        )

        node = {
            "prediction": majority,
            "samples": len(y),
            "gini": float(
                gini_impurity(counts)
            ),
            "distribution": {
                int(k): int(v)
                for k, v in Counter(y).items()
            },
            "depth": depth,
            "leaf": True
        }

        if (
            len(np.unique(y)) == 1
            or depth >= self.max_depth
            or len(y) < self.min_samples_split
        ):
            return node

        candidates = []

        for j, feature in enumerate(
            self.feature_names_
        ):

            result = gini_best_threshold(
                X[:, j],
                y,
                self.min_samples_leaf
            )

            if result is None:
                continue

            if result["gain"] <= self.min_gain:
                continue

            candidates.append({
                "feature": feature,
                "feature_index": j,
                **result
            })

        if not candidates:
            return node

        best = max(
            candidates,
            key=lambda item: item["gain"]
        )

        j = best["feature_index"]

        threshold = best["threshold"]

        left_mask = X[:, j] <= threshold

        right_mask = ~left_mask

        node.update({
            "leaf": False,
            **best
        })

        node["left"] = self._build_tree(
            X[left_mask],
            y[left_mask],
            depth + 1
        )

        node["right"] = self._build_tree(
            X[right_mask],
            y[right_mask],
            depth + 1
        )

        return node


# 4. Matematiksel doğrulama

assert np.isclose(
    gini_impurity([2, 0, 2]),
    0.5
)

assert np.isclose(
    gini_impurity([0, 0, 4]),
    0.0
)

assert np.isclose(
    gini_impurity([2, 2, 2]),
    2 / 3
)

example_x = np.array([
    10, 20, 30, 40, 50, 60
])

example_y = np.array([
    -1, -1, -1, 1, 1, 1
])

example_split = gini_best_threshold(
    example_x,
    example_y,
    min_leaf=1
)

assert np.isclose(
    example_split["threshold"], 35
)

assert np.isclose(
    example_split["parent_gini"], 0.5
)

assert np.isclose(
    example_split["weighted_gini"], 0
)

assert np.isclose(
    example_split["gain"], 0.5
)

example_X = pd.DataFrame({
    "Deger": example_x
})

example_model = GiniClassifier(
    max_depth=3,
    min_samples_split=2,
    min_samples_leaf=1
)

example_model.fit(
    example_X,
    example_y
)

assert np.array_equal(
    example_model.predict(example_X),
    example_y
)

print("Gini algoritma doğrulaması: BAŞARILI")

print("Örnek bölünme:", example_split)


# 5. Model eğitimi

gini_models = {}
gini_predictions = {}

gini_results_rows = []
gini_search_rows = []
gini_gain_rows = []

depth_candidates = [2, 3, 4, 5, 6, 8]

for asset, dataset in tree_datasets.items():

    print(f"\n{asset.upper()} eğitiliyor...")

    X_train = dataset["X_train"]

    X_validation = dataset["X_validation"]

    y_train = dataset["y_train"].to_numpy()

    y_validation = dataset[
        "y_validation"
    ].to_numpy()

    # Kök düğüm analizi

    for feature in X_train.columns:

        result = gini_best_threshold(
            X_train[feature].to_numpy(),
            y_train,
            min_leaf=5
        )

        if result is not None:

            gini_gain_rows.append({
                "asset": asset,
                "feature": feature,
                **result
            })

    # Temel model

    majority = int(
        np.argmax(
            np.bincount(
                y_train + 1,
                minlength=3
            )
        ) - 1
    )

    baseline_prediction = np.full(
        len(y_validation),
        majority
    )

    baseline = id3_metrics(
        y_validation,
        baseline_prediction
    )

    best_model = None
    best_score = -np.inf
    best_depth = None
    best_seconds = None

    # Derinlik optimizasyonu

    for depth in depth_candidates:

        start = perf_counter()

        model = GiniClassifier(
            max_depth=depth,
            min_samples_split=20,
            min_samples_leaf=5
        )

        model.fit(X_train, y_train)

        elapsed = perf_counter() - start

        train_pred = model.predict(X_train)

        val_pred = model.predict(X_validation)

        train_metrics = id3_metrics(
            y_train,
            train_pred
        )

        val_metrics = id3_metrics(
            y_validation,
            val_pred
        )

        stats = model.get_tree_stats()

        gini_search_rows.append({
            "asset": asset,
            "max_depth": depth,
            "actual_depth": stats["depth"],
            "nodes": stats["nodes"],
            "leaves": stats["leaves"],

            "train_accuracy":
                train_metrics["accuracy"],

            "validation_accuracy":
                val_metrics["accuracy"],

            "train_macro_f1":
                train_metrics["macro_f1"],

            "validation_macro_f1":
                val_metrics["macro_f1"],

            "validation_balanced_accuracy":
                val_metrics["balanced_accuracy"],

            "training_seconds": elapsed
        })

        score = val_metrics["macro_f1"]

        if score > best_score + 1e-12:

            best_score = score
            best_model = model
            best_depth = depth
            best_seconds = elapsed

    # Seçilen model

    gini_models[asset] = best_model

    train_pred = best_model.predict(X_train)

    val_pred = best_model.predict(X_validation)

    train_metrics = id3_metrics(
        y_train,
        train_pred
    )

    val_metrics = id3_metrics(
        y_validation,
        val_pred
    )

    stats = best_model.get_tree_stats()

    root = best_model.tree_

    gini_predictions[asset] = {
        "y_true": y_validation,
        "y_pred": val_pred
    }

    gini_results_rows.append({
        "asset": asset,

        "root_feature":
            root.get("feature", "Leaf"),

        "root_threshold":
            root.get("threshold", np.nan),

        "root_gini":
            root.get("gini", 0.0),

        "root_weighted_gini":
            root.get("weighted_gini", np.nan),

        "root_gain":
            root.get("gain", 0.0),

        "selected_depth": best_depth,

        "actual_depth": stats["depth"],

        "nodes": stats["nodes"],

        "leaves": stats["leaves"],

        "train_accuracy":
            train_metrics["accuracy"],

        "validation_accuracy":
            val_metrics["accuracy"],

        "validation_balanced_accuracy":
            val_metrics["balanced_accuracy"],

        "validation_macro_f1":
            val_metrics["macro_f1"],

        "baseline_accuracy":
            baseline["accuracy"],

        "baseline_balanced_accuracy":
            baseline["balanced_accuracy"],

        "baseline_macro_f1":
            baseline["macro_f1"],

        "accuracy_gain_pp": (
            val_metrics["accuracy"]
            - baseline["accuracy"]
        ) * 100,

        "macro_f1_gain": (
            val_metrics["macro_f1"]
            - baseline["macro_f1"]
        ),

        "training_seconds": best_seconds
    })


# 6. Sonuç tabloları

gini_results = pd.DataFrame(
    gini_results_rows
)

gini_search = pd.DataFrame(
    gini_search_rows
)

gini_gains = pd.DataFrame(
    gini_gain_rows
)

print("\nGINI MODEL SONUÇLARI")

display(gini_results.round(4))

print("\nGINI DERİNLİK OPTİMİZASYONU")

display(gini_search.round(4))

print("\nGINI KÖK DÜĞÜM ANALİZİ")

display(
    gini_gains.sort_values(
        ["asset", "gain"],
        ascending=[True, False]
    ).round(6)
)


# 7. Derinlik optimizasyonu grafikleri

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for ax, asset in zip(
    axes.flat,
    gini_models
):

    subset = gini_search[
        gini_search["asset"] == asset
    ]

    ax.plot(
        subset["max_depth"],
        subset["train_macro_f1"],
        marker="o",
        label="Egitim"
    )

    ax.plot(
        subset["max_depth"],
        subset["validation_macro_f1"],
        marker="s",
        label="Dogrulama"
    )

    selected = gini_results.loc[
        gini_results["asset"] == asset,
        "selected_depth"
    ].iloc[0]

    ax.axvline(
        selected,
        color="red",
        linestyle="--",
        label=f"Secilen={selected}"
    )

    ax.set_title(asset.upper())

    ax.set_xlabel("Agac derinligi")

    ax.set_ylabel("Macro F1")

    ax.legend()

    ax.grid(alpha=0.25)

fig.suptitle(
    "Gini - Derinlik Optimizasyonu",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS /
    "gini_depth_optimization.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 8. Confusion Matrix grafikleri

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)

for ax, asset in zip(
    axes.flat,
    gini_predictions
):

    prediction = gini_predictions[asset]

    cm = confusion_matrix(
        prediction["y_true"],
        prediction["y_pred"],
        labels=[-1, 0, 1]
    )

    ax.imshow(cm, cmap="Blues")

    for i in range(3):

        for j in range(3):

            ax.text(
                j, i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > cm.max() / 2
                    else "black"
                )
            )

    ax.set_xticks(
        range(3),
        ["Dusus", "Sabit", "Yukselis"]
    )

    ax.set_yticks(
        range(3),
        ["Dusus", "Sabit", "Yukselis"]
    )

    ax.set_title(asset.upper())

    ax.set_xlabel("Tahmin")

    ax.set_ylabel("Gercek")

fig.suptitle(
    "Gini - Confusion Matrix",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS /
    "gini_confusion_matrices.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 9. Üç algoritmanın karşılaştırılması

gini_comparison = id3_c45_comparison.merge(
    gini_results[[
        "asset",
        "validation_accuracy",
        "validation_macro_f1",
        "validation_balanced_accuracy"
    ]].rename(columns={
        "validation_accuracy":
            "validation_accuracy_gini",

        "validation_macro_f1":
            "validation_macro_f1_gini",

        "validation_balanced_accuracy":
            "validation_balanced_accuracy_gini"
    }),
    on="asset"
)

print("\nID3 - C4.5 - GINI KARŞILAŞTIRMASI")

display(gini_comparison.round(4))

comparison = gini_comparison.set_index(
    "asset"
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(18, 6)
)

comparison[[
    "baseline_accuracy",
    "validation_accuracy_id3",
    "validation_accuracy_c45",
    "validation_accuracy_gini"
]].plot(
    kind="bar",
    ax=axes[0],
    rot=0
)

axes[0].set_title(
    "Accuracy Karsilastirmasi"
)

axes[0].set_ylim(0, 1)

axes[0].legend([
    "Temel Model",
    "ID3",
    "C4.5",
    "Gini"
])

comparison[[
    "baseline_macro_f1",
    "validation_macro_f1_id3",
    "validation_macro_f1_c45",
    "validation_macro_f1_gini"
]].plot(
    kind="bar",
    ax=axes[1],
    rot=0
)

axes[1].set_title(
    "Macro F1 Karsilastirmasi"
)

axes[1].set_ylim(0, 1)

axes[1].legend([
    "Temel Model",
    "ID3",
    "C4.5",
    "Gini"
])

plt.tight_layout()

plt.savefig(
    TREE_REPORTS /
    "id3_c45_gini_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 10. Raporları kaydet

gini_results.to_csv(
    TREE_REPORTS / "gini_results.csv",
    index=False
)

gini_search.to_csv(
    TREE_REPORTS / "gini_depth_search.csv",
    index=False
)

gini_gains.to_csv(
    TREE_REPORTS / "gini_gain_analysis.csv",
    index=False
)

gini_comparison.to_csv(
    TREE_REPORTS / "id3_c45_gini_comparison.csv",
    index=False
)


# 11. Son kontroller

assert len(gini_models) == 6

assert len(gini_results) == 6

assert len(gini_search) == 36

assert len(gini_gains) == 48

assert len(gini_comparison) == 6

assert (
    gini_gains["gain"] >= -1e-12
).all()

assert (
    gini_gains["weighted_gini"]
    <= gini_gains["parent_gini"] + 1e-12
).all()

for asset, prediction in gini_predictions.items():

    assert len(
        prediction["y_true"]
    ) == len(
        prediction["y_pred"]
    )

    assert set(
        prediction["y_pred"]
    ).issubset({-1, 0, 1})

for column in [
    "validation_accuracy",
    "validation_macro_f1",
    "validation_balanced_accuracy"
]:

    assert gini_results[
        column
    ].between(0, 1).all()


# 12. Genel özet

print("\nGINI GENEL ÖZETİ")

print(
    "Eğitilen model:",
    len(gini_models)
)

print(
    "Denenen model:",
    len(gini_search)
)

print(
    "Ortalama doğrulama Accuracy (%):",
    round(
        gini_results[
            "validation_accuracy"
        ].mean() * 100,
        4
    )
)

print(
    "Ortalama Balanced Accuracy (%):",
    round(
        gini_results[
            "validation_balanced_accuracy"
        ].mean() * 100,
        4
    )
)

print(
    "Ortalama Macro F1:",
    round(
        gini_results[
            "validation_macro_f1"
        ].mean(),
        4
    )
)

print(
    "Macro F1 açısından temel modeli geçen:",
    (gini_results["macro_f1_gain"] > 0).sum(),
    "/ 6"
)

print(
    "Macro F1 açısından ID3'ü geçen:",
    (
        gini_comparison["validation_macro_f1_gini"]
        >
        gini_comparison["validation_macro_f1_id3"]
    ).sum(),
    "/ 6"
)

print(
    "Macro F1 açısından C4.5'i geçen:",
    (
        gini_comparison["validation_macro_f1_gini"]
        >
        gini_comparison["validation_macro_f1_c45"]
    ).sum(),
    "/ 6"
)

print("Test verisi: Kullanılmadı")

print("Rapor klasörü:", TREE_REPORTS)

print("\nGini kontrolleri: BAŞARILI")

print("GINI ALGORİTMASI TAMAMLANDI.")
