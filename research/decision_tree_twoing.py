# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 45
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# ASAMA 6.5 - TWOING ALGORITMASI
# ==================================================

TWOING_CLASSES = np.array([-1, 0, 1])

TWOING_DEPTHS = [2, 3, 4, 5, 6, 8]

twoing_models = {}
twoing_predictions = {}

twoing_result_rows = []
twoing_depth_rows = []
twoing_root_rows = []


# 1. Twoing bolunme hesaplamasi

def twoing_best_split(values, y, min_samples_leaf=5):

    values = np.asarray(values, dtype=float)
    y = np.asarray(y, dtype=int)

    n = len(y)

    if n < 2 * min_samples_leaf:
        return None

    order = np.argsort(values, kind="stable")

    sorted_values = values[order]
    sorted_y = y[order]

    # Siniflarin kumulatif frekanslari

    encoded = (
        sorted_y[:, None] == TWOING_CLASSES
    ).astype(float)

    cumulative = np.cumsum(encoded, axis=0)

    positions = np.arange(
        min_samples_leaf,
        n - min_samples_leaf + 1
    )

    # Yalnizca farkli degerler arasinda bolunme

    positions = positions[
        sorted_values[positions - 1]
        < sorted_values[positions]
    ]

    if len(positions) == 0:
        return None

    left_counts = cumulative[positions - 1]

    right_counts = (
        cumulative[-1] - left_counts
    )

    left_sizes = positions.astype(float)
    right_sizes = n - left_sizes

    left_probs = (
        left_counts / left_sizes[:, None]
    )

    right_probs = (
        right_counts / right_sizes[:, None]
    )

    p_left = left_sizes / n
    p_right = right_sizes / n

    class_difference = np.abs(
        left_probs - right_probs
    ).sum(axis=1)

    # Derste kullanilan Twoing formulu

    scores = (
        2 * p_left * p_right
        * class_difference ** 2
    )

    best_index = int(np.argmax(scores))

    position = positions[best_index]

    threshold = (
        sorted_values[position - 1]
        + sorted_values[position]
    ) / 2

    return {
        "threshold": float(threshold),
        "p_left": float(p_left[best_index]),
        "p_right": float(p_right[best_index]),
        "class_difference": float(
            class_difference[best_index]
        ),
        "twoing_score": float(scores[best_index]),
        "left_samples": int(position),
        "right_samples": int(n - position)
    }


# 2. Twoing karar agaci sinifi

class TwoingDecisionTree:

    def __init__(
        self,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        min_score=1e-12
    ):

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_score = min_score

        self.tree = None
        self.feature_names = None

    def majority_class(self, y):

        counts = np.array([
            np.sum(y == label)
            for label in TWOING_CLASSES
        ])

        return int(
            TWOING_CLASSES[np.argmax(counts)]
        )

    def fit(self, X, y):

        self.feature_names = list(X.columns)

        X = X.to_numpy(dtype=float)
        y = np.asarray(y, dtype=int)

        self.tree = self._build_tree(X, y, 0)

        return self

    def _build_tree(self, X, y, depth):

        prediction = self.majority_class(y)

        node = {
            "prediction": prediction,
            "samples": len(y),
            "depth": depth,
            "class_counts": {
                int(label): int(np.sum(y == label))
                for label in TWOING_CLASSES
            }
        }

        # Durma kosullari

        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or len(np.unique(y)) == 1
        ):

            node["leaf"] = True
            return node

        best_split = None
        best_feature = None

        # En yuksek Twoing skorunu ara

        for feature_index in range(X.shape[1]):

            split = twoing_best_split(
                X[:, feature_index],
                y,
                self.min_samples_leaf
            )

            if split is None:
                continue

            if (
                best_split is None
                or split["twoing_score"]
                > best_split["twoing_score"]
            ):

                best_split = split
                best_feature = feature_index

        if (
            best_split is None
            or best_split["twoing_score"]
            <= self.min_score
        ):

            node["leaf"] = True
            return node

        threshold = best_split["threshold"]

        left_mask = X[:, best_feature] <= threshold
        right_mask = ~left_mask

        node.update({
            "leaf": False,
            "feature_index": best_feature,
            "feature": self.feature_names[best_feature],
            "threshold": threshold,
            "twoing_score": best_split["twoing_score"],
            "p_left": best_split["p_left"],
            "p_right": best_split["p_right"],
            "class_difference": (
                best_split["class_difference"]
            )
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

    def _predict_row(self, row, node):

        while not node["leaf"]:

            if (
                row[node["feature_index"]]
                <= node["threshold"]
            ):

                node = node["left"]

            else:

                node = node["right"]

        return node["prediction"]

    def predict(self, X):

        values = X[
            self.feature_names
        ].to_numpy(dtype=float)

        return np.array([
            self._predict_row(row, self.tree)
            for row in values
        ])

    def tree_statistics(self):

        def visit(node):

            if node["leaf"]:

                return {
                    "nodes": 1,
                    "leaves": 1,
                    "depth": node["depth"]
                }

            left = visit(node["left"])
            right = visit(node["right"])

            return {
                "nodes": (
                    1 + left["nodes"] + right["nodes"]
                ),
                "leaves": (
                    left["leaves"] + right["leaves"]
                ),
                "depth": max(
                    left["depth"],
                    right["depth"]
                )
            }

        return visit(self.tree)


# 3. Algoritma dogrulamasi

example_values = np.array([
    10, 20, 30, 40, 50, 60
])

example_y = np.array([
    -1, -1, -1, 1, 1, 1
])

example_split = twoing_best_split(
    example_values,
    example_y,
    min_samples_leaf=1
)

assert np.isclose(
    example_split["threshold"], 35.0
)

assert np.isclose(
    example_split["twoing_score"], 2.0
)

assert twoing_best_split(
    np.ones(10),
    np.array([-1, 1] * 5),
    min_samples_leaf=2
) is None

example_X = pd.DataFrame({
    "example": example_values
})

example_model = TwoingDecisionTree(
    max_depth=2,
    min_samples_split=2,
    min_samples_leaf=1
)

example_model.fit(example_X, example_y)

assert np.array_equal(
    example_model.predict(example_X),
    example_y
)

print("Twoing algoritma dogrulamasi: BASARILI")

print("Ornek bolunme:", example_split)


# 4. Degerlendirme fonksiyonu

def twoing_metrics(y_true, y_pred):

    return {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "balanced_accuracy": (
            balanced_accuracy_score(
                y_true, y_pred
            )
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=TWOING_CLASSES,
            average="macro",
            zero_division=0
        )
    }


# 5. Alti varlik icin model egitimi

for asset, dataset in tree_datasets.items():

    print(f"\n{asset.upper()} egitiliyor...")

    X_train = dataset["X_train"]
    X_validation = dataset["X_validation"]

    y_train = dataset["y_train"]
    y_validation = dataset["y_validation"]

    # Temel model: egitim cogunluk sinifi

    majority_class = int(
        y_train.value_counts().idxmax()
    )

    baseline_predictions = np.full(
        len(y_validation),
        majority_class
    )

    baseline = twoing_metrics(
        y_validation,
        baseline_predictions
    )

    # Kok dugum adaylari

    for feature in tree_features:

        split = twoing_best_split(
            X_train[feature].to_numpy(),
            y_train.to_numpy(),
            min_samples_leaf=5
        )

        if split is not None:

            twoing_root_rows.append({
                "asset": asset,
                "feature": feature,
                **split
            })

    best_model = None
    best_result = None
    best_predictions = None

    # Derinlik optimizasyonu

    for depth in TWOING_DEPTHS:

        start_time = time.perf_counter()

        model = TwoingDecisionTree(
            max_depth=depth,
            min_samples_split=10,
            min_samples_leaf=5
        )

        model.fit(X_train, y_train)

        training_seconds = (
            time.perf_counter() - start_time
        )

        train_predictions = model.predict(X_train)

        validation_predictions = model.predict(
            X_validation
        )

        train_metrics = twoing_metrics(
            y_train,
            train_predictions
        )

        validation_metrics = twoing_metrics(
            y_validation,
            validation_predictions
        )

        stats = model.tree_statistics()

        result = {
            "asset": asset,
            "max_depth": depth,
            "actual_depth": stats["depth"],
            "nodes": stats["nodes"],
            "leaves": stats["leaves"],

            "train_accuracy": (
                train_metrics["accuracy"]
            ),

            "validation_accuracy": (
                validation_metrics["accuracy"]
            ),

            "train_macro_f1": (
                train_metrics["macro_f1"]
            ),

            "validation_macro_f1": (
                validation_metrics["macro_f1"]
            ),

            "validation_balanced_accuracy": (
                validation_metrics["balanced_accuracy"]
            ),

            "training_seconds": training_seconds
        }

        twoing_depth_rows.append(result)

        # En iyi model Macro F1 ile secilir.
        # Esitlikte daha sig agac korunur.

        if (
            best_result is None
            or result["validation_macro_f1"]
            > best_result["validation_macro_f1"]
        ):

            best_model = model
            best_result = result.copy()

            best_predictions = (
                validation_predictions.copy()
            )

    twoing_models[asset] = best_model

    twoing_predictions[asset] = best_predictions

    root = best_model.tree

    twoing_result_rows.append({
        "asset": asset,

        "root_feature": root.get("feature"),

        "root_threshold": root.get("threshold"),

        "root_twoing_score": root.get(
            "twoing_score", 0
        ),

        "root_p_left": root.get("p_left"),

        "root_p_right": root.get("p_right"),

        "selected_depth": best_result["max_depth"],

        "actual_depth": best_result["actual_depth"],

        "nodes": best_result["nodes"],

        "leaves": best_result["leaves"],

        "train_accuracy": (
            best_result["train_accuracy"]
        ),

        "validation_accuracy": (
            best_result["validation_accuracy"]
        ),

        "validation_balanced_accuracy": (
            best_result["validation_balanced_accuracy"]
        ),

        "validation_macro_f1": (
            best_result["validation_macro_f1"]
        ),

        "baseline_accuracy": baseline["accuracy"],

        "baseline_balanced_accuracy": (
            baseline["balanced_accuracy"]
        ),

        "baseline_macro_f1": baseline["macro_f1"],

        "accuracy_gain_pp": (
            best_result["validation_accuracy"]
            - baseline["accuracy"]
        ) * 100,

        "macro_f1_gain": (
            best_result["validation_macro_f1"]
            - baseline["macro_f1"]
        ),

        "training_seconds": (
            best_result["training_seconds"]
        )
    })


# 6. Sonuc tablolari

twoing_results = pd.DataFrame(
    twoing_result_rows
)

twoing_depth_results = pd.DataFrame(
    twoing_depth_rows
)

twoing_root_analysis = pd.DataFrame(
    twoing_root_rows
).sort_values(
    ["asset", "twoing_score"],
    ascending=[True, False]
)

print("\nTWOING MODEL SONUCLARI")

display(twoing_results.round(4))

print("\nTWOING DERINLIK OPTIMIZASYONU")

display(twoing_depth_results.round(4))

print("\nTWOING KOK DUGUM ANALIZI")

display(twoing_root_analysis.round(6))


# 7. Derinlik optimizasyonu grafikleri

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for ax, asset in zip(
    axes.ravel(),
    twoing_results["asset"]
):

    subset = twoing_depth_results[
        twoing_depth_results["asset"] == asset
    ]

    selected_depth = twoing_results.loc[
        twoing_results["asset"] == asset,
        "selected_depth"
    ].iloc[0]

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

    ax.axvline(
        selected_depth,
        color="red",
        linestyle="--",
        label=f"Secilen={selected_depth}"
    )

    ax.set_title(asset.upper())
    ax.set_xlabel("Agac derinligi")
    ax.set_ylabel("Macro F1")
    ax.grid(alpha=0.25)
    ax.legend()

fig.suptitle(
    "Twoing - Derinlik Optimizasyonu",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS / "twoing_depth_optimization.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 8. Confusion Matrix grafikleri

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for ax, asset in zip(
    axes.ravel(),
    twoing_results["asset"]
):

    matrix = confusion_matrix(
        tree_datasets[asset]["y_validation"],
        twoing_predictions[asset],
        labels=TWOING_CLASSES
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[
            "Dusus", "Sabit", "Yukselis"
        ]
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(asset.upper())
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")

fig.suptitle(
    "Twoing - Confusion Matrix",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS / "twoing_confusion_matrix.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 9. Temel model ile karsilastirma

fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 5)
)

comparison = twoing_results.set_index("asset")

comparison[
    ["baseline_accuracy", "validation_accuracy"]
].plot(
    kind="bar",
    ax=axes[0],
    rot=0
)

axes[0].set_title(
    "Twoing - Accuracy Karsilastirmasi"
)

axes[0].legend([
    "Temel Model", "Twoing"
])

axes[0].set_ylim(0, 1)
axes[0].grid(axis="y", alpha=0.2)

comparison[
    ["baseline_macro_f1", "validation_macro_f1"]
].plot(
    kind="bar",
    ax=axes[1],
    rot=0
)

axes[1].set_title(
    "Twoing - Macro F1 Karsilastirmasi"
)

axes[1].legend([
    "Temel Model", "Twoing"
])

axes[1].set_ylim(0, 1)
axes[1].grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS / "twoing_baseline_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 10. Raporlari kaydet

twoing_results.to_csv(
    TREE_REPORTS / "twoing_results.csv",
    index=False
)

twoing_depth_results.to_csv(
    TREE_REPORTS / "twoing_depth_results.csv",
    index=False
)

twoing_root_analysis.to_csv(
    TREE_REPORTS / "twoing_root_analysis.csv",
    index=False
)


# 11. Son kontroller

assert len(twoing_models) == 6

assert len(twoing_results) == 6

assert len(twoing_depth_results) == 36

assert len(twoing_root_analysis) == 48

for asset, model in twoing_models.items():

    predictions = twoing_predictions[asset]

    y_validation = tree_datasets[asset][
        "y_validation"
    ]

    assert len(predictions) == len(y_validation)

    assert set(predictions).issubset(
        {-1, 0, 1}
    )

    assert model.tree_statistics()["depth"] <= (
        model.max_depth
    )

    assert np.isfinite(predictions).all()

    assert np.array_equal(
        predictions,
        model.predict(
            tree_datasets[asset]["X_validation"]
        )
    )


# 12. Genel ozet

print("\nTWOING GENEL OZETI")

print("Egitilen model:", len(twoing_models))

print("Denenen model:", len(twoing_depth_results))

print(
    "Ortalama dogrulama Accuracy (%):",
    round(
        twoing_results[
            "validation_accuracy"
        ].mean() * 100,
        4
    )
)

print(
    "Ortalama Balanced Accuracy (%):",
    round(
        twoing_results[
            "validation_balanced_accuracy"
        ].mean() * 100,
        4
    )
)

print(
    "Ortalama Macro F1:",
    round(
        twoing_results[
            "validation_macro_f1"
        ].mean(),
        4
    )
)

print(
    "Macro F1 acisindan temel modeli gecen:",
    (
        twoing_results["macro_f1_gain"] > 0
    ).sum(),
    "/ 6"
)

print("Test verisi: Kullanilmadi")

print("Rapor klasoru:", TREE_REPORTS)

print("\nTwoing kontrolleri: BASARILI")

print("TWOING ALGORITMASI TAMAMLANDI.")
