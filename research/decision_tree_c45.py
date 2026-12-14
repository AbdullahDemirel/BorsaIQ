# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 43
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter
from time import perf_counter
from sklearn.metrics import confusion_matrix

# 1. Entropi ve Gain Ratio hesaplamaları

def c45_entropy_counts(counts):

    counts = np.asarray(counts, dtype=float)

    total = counts.sum(axis=-1, keepdims=True)

    probabilities = np.divide(
        counts,
        total,
        out=np.zeros_like(counts),
        where=total > 0
    )

    logs = np.zeros_like(probabilities)

    np.log2(
        probabilities,
        out=logs,
        where=probabilities > 0
    )

    return -np.sum(
        probabilities * logs,
        axis=-1
    )


def c45_best_threshold(x, y, min_leaf=5):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)

    n = len(y)

    if n < 2 * min_leaf:
        return None

    order = np.argsort(x, kind="stable")

    xs = x[order]
    ys = y[order]

    # Sınıflar: -1, 0, 1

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

    parent_entropy = c45_entropy_counts(
        total
    )

    gains = parent_entropy - (
        left_weight *
        c45_entropy_counts(left_counts)
        +
        right_weight *
        c45_entropy_counts(right_counts)
    )

    split_information = (
        -left_weight * np.log2(left_weight)
        -right_weight * np.log2(right_weight)
    )

    ratios = np.divide(
        gains,
        split_information,
        out=np.zeros_like(gains),
        where=split_information > 0
    )

    thresholds = (
        xs[:-1][valid]
        + xs[1:][valid]
    ) / 2

    # Özellik için en yüksek bilgi kazancına
    # sahip sayısal eşik seçilir.

    best = int(np.argmax(gains))

    return {
        "threshold": float(thresholds[best]),
        "gain": float(gains[best]),
        "split_information": float(
            split_information[best]
        ),
        "gain_ratio": float(ratios[best])
    }


# 2. C4.5 algoritması

class C45Classifier:

    def __init__(
        self,
        max_depth=5,
        min_samples_split=20,
        min_samples_leaf=5,
        min_gain=1e-9
    ):

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain

        self.tree_ = None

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
            "entropy": float(
                c45_entropy_counts(counts)
            ),
            "distribution": {
                int(k): int(v)
                for k, v in Counter(y).items()
            },
            "depth": depth,
            "leaf": True
        }

        # Durma koşulları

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

            result = c45_best_threshold(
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

        # C4.5 ortalama bilgi kazancı filtresi

        average_gain = np.mean([
            item["gain"]
            for item in candidates
        ])

        eligible = [
            item for item in candidates
            if item["gain"] >= average_gain - 1e-12
        ]

        best = max(
            eligible,
            key=lambda item: item["gain_ratio"]
        )

        j = best["feature_index"]

        threshold = best["threshold"]

        left_mask = X[:, j] <= threshold

        right_mask = ~left_mask

        if (
            left_mask.sum() < self.min_samples_leaf
            or right_mask.sum() < self.min_samples_leaf
        ):
            return node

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

    def fit(self, X, y):

        self.feature_names_ = list(X.columns)

        X = X.to_numpy(dtype=float)

        y = np.asarray(y, dtype=int)

        assert np.isfinite(X).all()

        assert set(np.unique(y)).issubset(
            {-1, 0, 1}
        )

        self.tree_ = self._build_tree(
            X, y, depth=0
        )

        return self

    def _predict_row(self, row):

        node = self.tree_

        while not node["leaf"]:

            j = node["feature_index"]

            if row[j] <= node["threshold"]:

                node = node["left"]

            else:

                node = node["right"]

        return node["prediction"]

    def predict(self, X):

        if self.tree_ is None:
            raise ValueError(
                "Model henüz eğitilmedi."
            )

        values = X[
            self.feature_names_
        ].to_numpy(dtype=float)

        return np.array([
            self._predict_row(row)
            for row in values
        ])

    def get_tree_stats(self):

        def visit(node):

            if node["leaf"]:
                return 1, 1, node["depth"]

            left = visit(node["left"])

            right = visit(node["right"])

            return (
                1 + left[0] + right[0],
                left[1] + right[1],
                max(left[2], right[2])
            )

        nodes, leaves, depth = visit(
            self.tree_
        )

        return {
            "nodes": nodes,
            "leaves": leaves,
            "depth": depth
        }


# 3. Matematiksel doğrulama

assert np.isclose(
    c45_entropy_counts([2, 0, 2]),
    1.0
)

assert np.isclose(
    c45_entropy_counts([0, 0, 4]),
    0.0
)

example_x = np.array([
    10, 20, 30, 40, 50, 60
])

example_y = np.array([
    -1, -1, -1, 1, 1, 1
])

example_split = c45_best_threshold(
    example_x,
    example_y,
    min_leaf=1
)

assert np.isclose(
    example_split["threshold"], 35
)

assert np.isclose(
    example_split["gain"], 1
)

assert np.isclose(
    example_split["split_information"], 1
)

assert np.isclose(
    example_split["gain_ratio"], 1
)

example_X = pd.DataFrame({
    "Deger": example_x
})

example_model = C45Classifier(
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

print("C4.5 algoritma doğrulaması: BAŞARILI")

print("Örnek bölünme:", example_split)


# 4. Model eğitimi

c45_models = {}
c45_predictions = {}

c45_results_rows = []
c45_search_rows = []
c45_gain_rows = []

depth_candidates = [2, 3, 4, 5, 6, 8]

for asset, dataset in tree_datasets.items():

    print(f"\n{asset.upper()} eğitiliyor...")

    X_train = dataset["X_train"]

    X_validation = dataset["X_validation"]

    y_train = dataset["y_train"].to_numpy()

    y_validation = dataset[
        "y_validation"
    ].to_numpy()

    # Kök düğüm eşik analizi

    for feature in X_train.columns:

        result = c45_best_threshold(
            X_train[feature].to_numpy(),
            y_train,
            min_leaf=5
        )

        if result is not None:

            c45_gain_rows.append({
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

        model = C45Classifier(
            max_depth=depth,
            min_samples_split=20,
            min_samples_leaf=5
        )

        model.fit(X_train, y_train)

        elapsed = perf_counter() - start

        train_pred = model.predict(
            X_train
        )

        val_pred = model.predict(
            X_validation
        )

        train_metrics = id3_metrics(
            y_train,
            train_pred
        )

        val_metrics = id3_metrics(
            y_validation,
            val_pred
        )

        stats = model.get_tree_stats()

        c45_search_rows.append({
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

    c45_models[asset] = best_model

    train_pred = best_model.predict(
        X_train
    )

    val_pred = best_model.predict(
        X_validation
    )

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

    c45_predictions[asset] = {
        "y_true": y_validation,
        "y_pred": val_pred
    }

    c45_results_rows.append({
        "asset": asset,

        "root_feature":
            root.get("feature", "Leaf"),

        "root_threshold":
            root.get("threshold", np.nan),

        "root_gain":
            root.get("gain", 0.0),

        "root_gain_ratio":
            root.get("gain_ratio", 0.0),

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


# 5. Sonuç tabloları

c45_results = pd.DataFrame(
    c45_results_rows
)

c45_search = pd.DataFrame(
    c45_search_rows
)

c45_gains = pd.DataFrame(
    c45_gain_rows
)

print("\nC4.5 MODEL SONUÇLARI")

display(c45_results.round(4))

print("\nC4.5 DERİNLİK OPTİMİZASYONU")

display(c45_search.round(4))

print("\nC4.5 KÖK DÜĞÜM EŞİKLERİ")

display(
    c45_gains.sort_values(
        ["asset", "gain_ratio"],
        ascending=[True, False]
    ).round(6)
)


# 6. Derinlik optimizasyonu grafikleri

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for ax, asset in zip(
    axes.flat,
    c45_models
):

    subset = c45_search[
        c45_search["asset"] == asset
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

    selected = c45_results.loc[
        c45_results["asset"] == asset,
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
    "C4.5 - Derinlik Optimizasyonu",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS /
    "c45_depth_optimization.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 7. Confusion Matrix grafikleri

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)

for ax, asset in zip(
    axes.flat,
    c45_predictions
):

    prediction = c45_predictions[asset]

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
    "C4.5 - Confusion Matrix",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS /
    "c45_confusion_matrices.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 8. ID3 ve C4.5 karşılaştırması

id3_c45_comparison = id3_results[[
    "asset",
    "baseline_accuracy",
    "baseline_macro_f1",
    "validation_accuracy",
    "validation_macro_f1",
    "validation_balanced_accuracy"
]].merge(
    c45_results[[
        "asset",
        "validation_accuracy",
        "validation_macro_f1",
        "validation_balanced_accuracy"
    ]],
    on="asset",
    suffixes=("_id3", "_c45")
)

print("\nID3 VE C4.5 KARŞILAŞTIRMASI")

display(
    id3_c45_comparison.round(4)
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 5)
)

comparison = id3_c45_comparison.set_index(
    "asset"
)

comparison[[
    "baseline_accuracy",
    "validation_accuracy_id3",
    "validation_accuracy_c45"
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
    "Temel Model", "ID3", "C4.5"
])

comparison[[
    "baseline_macro_f1",
    "validation_macro_f1_id3",
    "validation_macro_f1_c45"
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
    "Temel Model", "ID3", "C4.5"
])

plt.tight_layout()

plt.savefig(
    TREE_REPORTS /
    "id3_c45_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 9. Raporları kaydet

c45_results.to_csv(
    TREE_REPORTS / "c45_results.csv",
    index=False
)

c45_search.to_csv(
    TREE_REPORTS / "c45_depth_search.csv",
    index=False
)

c45_gains.to_csv(
    TREE_REPORTS / "c45_gain_ratio.csv",
    index=False
)

id3_c45_comparison.to_csv(
    TREE_REPORTS / "id3_c45_comparison.csv",
    index=False
)


# 10. Son kontroller

assert len(c45_models) == 6

assert len(c45_results) == 6

assert len(c45_search) == 36

assert len(c45_gains) == 48

assert len(id3_c45_comparison) == 6

for asset, prediction in c45_predictions.items():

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

    assert c45_results[
        column
    ].between(0, 1).all()


# 11. Genel özet

print("\nC4.5 GENEL ÖZETİ")

print(
    "Eğitilen model:",
    len(c45_models)
)

print(
    "Denenen model:",
    len(c45_search)
)

print(
    "Ortalama doğrulama Accuracy (%):",
    round(
        c45_results[
            "validation_accuracy"
        ].mean() * 100,
        4
    )
)

print(
    "Ortalama Balanced Accuracy (%):",
    round(
        c45_results[
            "validation_balanced_accuracy"
        ].mean() * 100,
        4
    )
)

print(
    "Ortalama Macro F1:",
    round(
        c45_results[
            "validation_macro_f1"
        ].mean(),
        4
    )
)

print(
    "Macro F1 açısından temel modeli geçen:",
    (c45_results["macro_f1_gain"] > 0).sum(),
    "/ 6"
)

print(
    "Macro F1 açısından ID3'ü geçen:",
    (
        id3_c45_comparison[
            "validation_macro_f1_c45"
        ]
        >
        id3_c45_comparison[
            "validation_macro_f1_id3"
        ]
    ).sum(),
    "/ 6"
)

print("Test verisi: Kullanılmadı")

print("Rapor klasörü:", TREE_REPORTS)

print("\nC4.5 kontrolleri: BAŞARILI")

print("C4.5 ALGORİTMASI TAMAMLANDI.")
