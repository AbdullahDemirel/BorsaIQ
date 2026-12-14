# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 42
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter
from time import perf_counter

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)

# 1. Entropi

def id3_entropy(y):

    y = np.asarray(y)

    if len(y) == 0:
        return 0.0

    _, counts = np.unique(
        y, return_counts=True
    )

    probabilities = counts / len(y)

    return float(
        -np.sum(
            probabilities *
            np.log2(probabilities)
        )
    )


# 2. Bilgi kazancı

def id3_information_gain(X, y, feature):

    y = np.asarray(y)

    parent_entropy = id3_entropy(y)

    weighted_entropy = 0.0

    values = X[feature].to_numpy()

    for value in np.unique(values):

        mask = values == value

        weight = mask.sum() / len(y)

        weighted_entropy += (
            weight * id3_entropy(y[mask])
        )

    return parent_entropy - weighted_entropy


# 3. ID3 algoritması

class ID3Classifier:

    def __init__(
        self,
        max_depth=5,
        min_samples_split=20,
        min_samples_leaf=5,
        min_gain=1e-9
    ):

        self.max_depth = max_depth

        self.min_samples_split = (
            min_samples_split
        )

        self.min_samples_leaf = (
            min_samples_leaf
        )

        self.min_gain = min_gain

        self.tree_ = None

    def _majority(self, y):

        values, counts = np.unique(
            y, return_counts=True
        )

        return int(
            values[np.argmax(counts)]
        )

    def _build_tree(
        self, X, y, features, depth
    ):

        majority = self._majority(y)

        node = {
            "prediction": majority,
            "samples": len(y),
            "entropy": id3_entropy(y),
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
            or len(features) == 0
            or depth >= self.max_depth
            or len(y) < self.min_samples_split
        ):

            return node

        gains = {}

        for feature in features:

            counts = X[
                feature
            ].value_counts()

            if len(counts) < 2:
                continue

            if counts.min() < (
                self.min_samples_leaf
            ):
                continue

            gains[feature] = (
                id3_information_gain(
                    X, y, feature
                )
            )

        if not gains:
            return node

        best_feature = max(
            gains, key=gains.get
        )

        best_gain = gains[best_feature]

        if best_gain <= self.min_gain:
            return node

        node.update({
            "leaf": False,
            "feature": best_feature,
            "gain": best_gain,
            "children": {}
        })

        remaining = [
            f for f in features
            if f != best_feature
        ]

        values = X[
            best_feature
        ].to_numpy()

        for value in np.unique(values):

            mask = values == value

            node["children"][value] = (
                self._build_tree(
                    X.loc[mask].reset_index(
                        drop=True
                    ),
                    y[mask],
                    remaining,
                    depth + 1
                )
            )

        return node

    def fit(self, X, y):

        X = X.reset_index(drop=True)

        y = np.asarray(y)

        self.feature_names_ = list(
            X.columns
        )

        self.tree_ = self._build_tree(
            X,
            y,
            self.feature_names_,
            depth=0
        )

        return self

    def _predict_row(self, row, node):

        while not node["leaf"]:

            value = row[node["feature"]]

            if value not in node["children"]:

                return node["prediction"]

            node = node["children"][value]

        return node["prediction"]

    def predict(self, X):

        if self.tree_ is None:

            raise ValueError(
                "Model henüz eğitilmedi."
            )

        return np.array([
            self._predict_row(
                row, self.tree_
            )
            for _, row in X.iterrows()
        ])

    def get_tree_stats(self):

        def visit(node):

            if node["leaf"]:

                return 1, 1, node["depth"]

            children = [
                visit(child)
                for child in
                node["children"].values()
            ]

            nodes = 1 + sum(
                item[0] for item in children
            )

            leaves = sum(
                item[1] for item in children
            )

            depth = max(
                item[2] for item in children
            )

            return nodes, leaves, depth

        nodes, leaves, depth = visit(
            self.tree_
        )

        return {
            "nodes": nodes,
            "leaves": leaves,
            "depth": depth
        }


# 4. Algoritma doğrulaması

assert np.isclose(
    id3_entropy([0, 0, 1, 1]),
    1.0
)

assert np.isclose(
    id3_entropy([1, 1, 1]),
    0.0
)

assert np.isclose(
    id3_entropy([0, 1, 2]),
    np.log2(3)
)

X_example = pd.DataFrame({
    "Hava": [
        "Gunesli", "Gunesli",
        "Yagmurlu", "Yagmurlu",
        "Bulutlu", "Bulutlu"
    ],
    "Sicaklik": [
        "Yuksek", "Dusuk",
        "Yuksek", "Dusuk",
        "Yuksek", "Dusuk"
    ]
})

y_example = np.array([
    1, 1, -1, -1, 1, 1
])

example_model = ID3Classifier(
    max_depth=3,
    min_samples_split=2,
    min_samples_leaf=1
)

example_model.fit(
    X_example, y_example
)

assert example_model.tree_[
    "feature"
] == "Hava"

assert np.array_equal(
    example_model.predict(X_example),
    y_example
)

assert np.isclose(
    id3_information_gain(
        X_example, y_example, "Hava"
    ),
    id3_entropy(y_example)
)

print(
    "ID3 algoritma doğrulaması: BAŞARILI"
)

print(
    "Örnek kök düğüm:",
    example_model.tree_["feature"]
)

print(
    "Örnek bilgi kazancı:",
    round(example_model.tree_["gain"], 6)
)


# 5. Performans fonksiyonu

def id3_metrics(y_true, y_pred):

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
            labels=[-1, 0, 1],
            average="macro",
            zero_division=0
        )
    }


# 6. Varlık bazında model eğitimi

id3_models = {}

id3_results_rows = []

id3_search_rows = []

id3_gain_rows = []

id3_predictions = {}

depth_candidates = [2, 3, 4, 5, 6, 8]

for asset, dataset in tree_datasets.items():

    print(
        f"\n{asset.upper()} eğitiliyor..."
    )

    X_train = dataset["X_train_cat"]

    X_validation = dataset[
        "X_validation_cat"
    ]

    y_train = dataset[
        "y_train"
    ].to_numpy()

    y_validation = dataset[
        "y_validation"
    ].to_numpy()

    # Kök düğüm bilgi kazançları

    for feature in X_train.columns:

        id3_gain_rows.append({
            "asset": asset,
            "feature": feature,
            "entropy": id3_entropy(
                y_train
            ),
            "information_gain":
                id3_information_gain(
                    X_train,
                    y_train,
                    feature
                )
        })

    # Eğitim çoğunluk sınıfı

    values, counts = np.unique(
        y_train,
        return_counts=True
    )

    majority_class = values[
        np.argmax(counts)
    ]

    baseline_prediction = np.full(
        len(y_validation),
        majority_class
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

        model = ID3Classifier(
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
            y_train, train_pred
        )

        val_metrics = id3_metrics(
            y_validation, val_pred
        )

        stats = model.get_tree_stats()

        id3_search_rows.append({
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
                val_metrics[
                    "balanced_accuracy"
                ],

            "training_seconds": elapsed
        })

        score = val_metrics["macro_f1"]

        if score > best_score + 1e-12:

            best_score = score

            best_model = model

            best_depth = depth

            best_seconds = elapsed

    # Seçilen model

    id3_models[asset] = best_model

    train_pred = best_model.predict(
        X_train
    )

    val_pred = best_model.predict(
        X_validation
    )

    train_metrics = id3_metrics(
        y_train, train_pred
    )

    val_metrics = id3_metrics(
        y_validation, val_pred
    )

    stats = best_model.get_tree_stats()

    id3_predictions[asset] = {
        "y_true": y_validation,
        "y_pred": val_pred
    }

    id3_results_rows.append({
        "asset": asset,

        "root_feature":
            best_model.tree_.get(
                "feature", "Leaf"
            ),

        "root_gain":
            best_model.tree_.get(
                "gain", 0.0
            ),

        "selected_depth": best_depth,

        "actual_depth": stats["depth"],

        "nodes": stats["nodes"],

        "leaves": stats["leaves"],

        "train_accuracy":
            train_metrics["accuracy"],

        "validation_accuracy":
            val_metrics["accuracy"],

        "validation_balanced_accuracy":
            val_metrics[
                "balanced_accuracy"
            ],

        "validation_macro_f1":
            val_metrics["macro_f1"],

        "baseline_accuracy":
            baseline["accuracy"],

        "baseline_balanced_accuracy":
            baseline[
                "balanced_accuracy"
            ],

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


# 7. Sonuç tabloları

id3_results = pd.DataFrame(
    id3_results_rows
)

id3_search = pd.DataFrame(
    id3_search_rows
)

id3_gains = pd.DataFrame(
    id3_gain_rows
)

print("\nID3 MODEL SONUÇLARI")

display(id3_results.round(4))

print("\nID3 DERİNLİK OPTİMİZASYONU")

display(id3_search.round(4))

print("\nKÖK DÜĞÜM BİLGİ KAZANÇLARI")

display(
    id3_gains.sort_values(
        ["asset", "information_gain"],
        ascending=[True, False]
    ).round(6)
)


# 8. Derinlik optimizasyonu grafikleri

fig, axes = plt.subplots(
    2, 3, figsize=(18, 10)
)

for ax, asset in zip(
    axes.flat, id3_models
):

    subset = id3_search[
        id3_search["asset"] == asset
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

    selected = id3_results.loc[
        id3_results["asset"] == asset,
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
    "ID3 - Derinlik Optimizasyonu",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS /
    "id3_depth_optimization.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# 9. Confusion Matrix grafikleri

fig, axes = plt.subplots(
    2, 3, figsize=(16, 10)
)

for ax, asset in zip(
    axes.flat, id3_predictions
):

    prediction = id3_predictions[asset]

    cm = confusion_matrix(
        prediction["y_true"],
        prediction["y_pred"],
        labels=[-1, 0, 1]
    )

    ax.imshow(
        cm,
        cmap="Blues"
    )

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
    "ID3 - Confusion Matrix",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    TREE_REPORTS /
    "id3_confusion_matrices.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# 10. Temel model karşılaştırması

fig, axes = plt.subplots(
    1, 2, figsize=(16, 5)
)

comparison = id3_results.set_index(
    "asset"
)

comparison[[
    "baseline_accuracy",
    "validation_accuracy"
]].plot(
    kind="bar",
    ax=axes[0],
    rot=0
)

axes[0].set_title(
    "ID3 - Accuracy Karsilastirmasi"
)

axes[0].set_ylim(0, 1)

axes[0].legend([
    "Temel Model", "ID3"
])

comparison[[
    "baseline_macro_f1",
    "validation_macro_f1"
]].plot(
    kind="bar",
    ax=axes[1],
    rot=0
)

axes[1].set_title(
    "ID3 - Macro F1 Karsilastirmasi"
)

axes[1].set_ylim(0, 1)

axes[1].legend([
    "Temel Model", "ID3"
])

plt.tight_layout()

plt.savefig(
    TREE_REPORTS /
    "id3_baseline_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# 11. Raporları kaydet

id3_results.to_csv(
    TREE_REPORTS / "id3_results.csv",
    index=False
)

id3_search.to_csv(
    TREE_REPORTS / "id3_depth_search.csv",
    index=False
)

id3_gains.to_csv(
    TREE_REPORTS / "id3_information_gain.csv",
    index=False
)


# 12. Son kontroller

assert len(id3_models) == 6

assert len(id3_results) == 6

assert len(id3_search) == 36

assert len(id3_gains) == 48

for asset, prediction in (
    id3_predictions.items()
):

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

    assert id3_results[
        column
    ].between(0, 1).all()


# 13. Genel özet

print("\nID3 GENEL ÖZETİ")

print(
    "Eğitilen model:",
    len(id3_models)
)

print(
    "Denenen model:",
    len(id3_search)
)

print(
    "Ortalama doğrulama Accuracy (%):",
    round(
        id3_results[
            "validation_accuracy"
        ].mean() * 100,
        4
    )
)

print(
    "Ortalama Balanced Accuracy (%):",
    round(
        id3_results[
            "validation_balanced_accuracy"
        ].mean() * 100,
        4
    )
)

print(
    "Ortalama Macro F1:",
    round(
        id3_results[
            "validation_macro_f1"
        ].mean(),
        4
    )
)

print(
    "Macro F1 açısından temel modeli geçen:",
    (id3_results["macro_f1_gain"] > 0).sum(),
    "/ 6"
)

print("Test verisi: Kullanılmadı")

print("Rapor klasörü:", TREE_REPORTS)

print("\nID3 kontrolleri: BAŞARILI")

print("ID3 ALGORİTMASI TAMAMLANDI.")
