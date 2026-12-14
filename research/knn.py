# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 48
# ============================================================
# BORSAIQ - ASAMA 7.1
# KNN ALGORITMASI VE MATEMATIKSEL DOGRULAMA
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)

from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from time import perf_counter


class BorsaIQKNN:

    def __init__(
        self,
        n_neighbors=5,
        metric="euclidean",
        weights="uniform",
        batch_size=256
    ):

        if n_neighbors < 1:
            raise ValueError("K en az 1 olmalidir.")

        if metric not in ["euclidean", "manhattan"]:
            raise ValueError("Gecersiz uzaklik metrigi.")

        if weights not in ["uniform", "distance"]:
            raise ValueError("Gecersiz agirliklandirma.")

        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.batch_size = batch_size


    def fit(self, X, y):

        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y)

        if self.X_train.ndim != 2:
            raise ValueError("X iki boyutlu olmalidir.")

        if len(self.X_train) != len(self.y_train):
            raise ValueError("X ve y uzunluklari uyusmuyor.")

        if self.n_neighbors > len(self.X_train):
            raise ValueError("K egitim verisinden buyuk olamaz.")

        if not np.isfinite(self.X_train).all():
            raise ValueError("Egitim verisinde NaN veya Inf var.")

        self.classes_, self.y_encoded = np.unique(
            self.y_train,
            return_inverse=True
        )

        return self


    def kneighbors(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X iki boyutlu olmalidir.")

        if X.shape[1] != self.X_train.shape[1]:
            raise ValueError("Ozellik sayilari uyusmuyor.")

        if not np.isfinite(X).all():
            raise ValueError("Tahmin verisinde NaN veya Inf var.")

        metric = (
            "euclidean"
            if self.metric == "euclidean"
            else "cityblock"
        )

        all_distances = []
        all_indices = []

        for start in range(0, len(X), self.batch_size):

            batch = X[start:start + self.batch_size]

            distances = cdist(
                batch,
                self.X_train,
                metric=metric
            )

            indices = np.argsort(
                distances,
                axis=1,
                kind="stable"
            )[:, :self.n_neighbors]

            nearest_distances = np.take_along_axis(
                distances,
                indices,
                axis=1
            )

            all_distances.append(nearest_distances)
            all_indices.append(indices)

        return (
            np.vstack(all_distances),
            np.vstack(all_indices)
        )


    def predict_proba(self, X):

        distances, indices = self.kneighbors(X)

        probabilities = np.zeros(
            (len(indices), len(self.classes_))
        )

        for i in range(len(indices)):

            neighbor_labels = self.y_encoded[indices[i]]
            neighbor_distances = distances[i]

            if self.weights == "uniform":

                vote_weights = np.ones(
                    len(neighbor_labels)
                )

            else:

                zero_mask = neighbor_distances == 0

                if zero_mask.any():

                    vote_weights = zero_mask.astype(float)

                else:

                    vote_weights = 1.0 / neighbor_distances

            votes = np.bincount(
                neighbor_labels,
                weights=vote_weights,
                minlength=len(self.classes_)
            )

            probabilities[i] = votes / votes.sum()

        return probabilities


    def predict(self, X):

        probabilities = self.predict_proba(X)

        return self.classes_[
            np.argmax(probabilities, axis=1)
        ]


print("KNN algoritmasi olusturuldu.")


# ============================================================
# 1. MATEMATIKSEL DOGRULAMA
# ============================================================

X_example = np.array([
    [1, 1],
    [2, 1],
    [2, 3],
    [5, 4],
    [6, 5],
    [7, 5]
], dtype=float)

y_example = np.array([
    "Dusus",
    "Dusus",
    "Dusus",
    "Yukselis",
    "Yukselis",
    "Yukselis"
])

query = np.array([[5, 5]], dtype=float)

example_model = BorsaIQKNN(
    n_neighbors=3,
    metric="euclidean",
    weights="uniform"
)

example_model.fit(X_example, y_example)

distances, indices = example_model.kneighbors(query)

prediction = example_model.predict(query)[0]

probabilities = example_model.predict_proba(query)[0]

distance_table = pd.DataFrame({
    "Nokta": [f"P{i+1}" for i in range(len(X_example))],
    "X1": X_example[:, 0],
    "X2": X_example[:, 1],
    "Sinif": y_example,
    "Oklid_Uzakligi": np.sqrt(
        np.sum((X_example - query[0]) ** 2, axis=1)
    ),
    "Manhattan_Uzakligi": np.sum(
        np.abs(X_example - query[0]),
        axis=1
    )
})

distance_table["En_Yakin_Komsu"] = [
    i in indices[0]
    for i in range(len(X_example))
]

distance_table = distance_table.sort_values(
    "Oklid_Uzakligi"
)

print("\nMATEMATIKSEL KNN ORNEGI")

display(distance_table.round(4))

print("Sorgu noktasi:", query[0])
print("K degeri:", 3)
print("Tahmin:", prediction)

print("\nSinif oylama oranlari:")

for label, probability in zip(
    example_model.classes_,
    probabilities
):
    print(f"{label}: %{probability * 100:.2f}")

assert prediction == "Yukselis"

assert np.allclose(
    distances[0],
    [1, 1, 2]
)

assert np.isclose(probabilities.sum(), 1.0)

print("\nMatematiksel dogrulama: BASARILI")


# ============================================================
# 2. MATEMATIKSEL ORNEK GORSELLESTIRME
# ============================================================

fig, ax = plt.subplots(figsize=(9, 6))

for label, color in [
    ("Dusus", "red"),
    ("Yukselis", "green")
]:

    mask = y_example == label

    ax.scatter(
        X_example[mask, 0],
        X_example[mask, 1],
        s=140,
        color=color,
        label=label,
        edgecolors="black"
    )

for i, point in enumerate(X_example):

    ax.annotate(
        f"P{i+1}",
        point,
        xytext=(8, 8),
        textcoords="offset points"
    )

ax.scatter(
    query[0, 0],
    query[0, 1],
    color="blue",
    marker="*",
    s=350,
    label="Sorgu noktasi",
    zorder=5
)

for index in indices[0]:

    ax.plot(
        [query[0, 0], X_example[index, 0]],
        [query[0, 1], X_example[index, 1]],
        linestyle="--",
        color="gray"
    )

circle = plt.Circle(
    query[0],
    distances[0, -1],
    fill=False,
    linestyle="--",
    color="blue",
    alpha=0.6
)

ax.add_patch(circle)

ax.set_title("KNN - Matematiksel Dogrulama (K=3)")
ax.set_xlabel("Ozellik 1")
ax.set_ylabel("Ozellik 2")
ax.set_aspect("equal")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# ============================================================
# 3. SCIKIT-LEARN REFERANS DOGRULAMASI
# ============================================================

rng = np.random.default_rng(42)

X_reference_train = rng.normal(size=(500, 8))

y_reference_train = rng.choice(
    [0, 1, 2],
    size=500
).astype(np.int64)
X_reference_test = rng.normal(size=(100, 8))

scaler = StandardScaler()

X_reference_train = scaler.fit_transform(
    X_reference_train
)

X_reference_test = scaler.transform(
    X_reference_test
)

verification_results = []

for metric in ["euclidean", "manhattan"]:

    for weights in ["uniform", "distance"]:

        for k in [3, 5, 7, 11]:

            custom_model = BorsaIQKNN(
                n_neighbors=k,
                metric=metric,
                weights=weights
            )

            sklearn_model = KNeighborsClassifier(
                n_neighbors=k,
                metric=metric,
                weights=weights,
                algorithm="brute"
            )

            custom_model.fit(
                X_reference_train,
                y_reference_train
            )

            sklearn_model.fit(
                X_reference_train,
                y_reference_train
            )

            custom_predictions = custom_model.predict(
                X_reference_test
            )

            sklearn_predictions = sklearn_model.predict(
                X_reference_test
            )

            custom_proba = custom_model.predict_proba(
                X_reference_test
            )

            sklearn_proba = sklearn_model.predict_proba(
                X_reference_test
            )

            prediction_match = np.array_equal(
                custom_predictions,
                sklearn_predictions
            )

            probability_match = np.allclose(
                custom_proba,
                sklearn_proba,
                atol=1e-8
            )

            verification_results.append({
                "metric": metric,
                "weights": weights,
                "k": k,
                "prediction_match": prediction_match,
                "probability_match": probability_match,
                "agreement": np.mean(
                    custom_predictions == sklearn_predictions
                )
            })

verification_df = pd.DataFrame(
    verification_results
)

print("\nSCIKIT-LEARN REFERANS DOGRULAMASI")

display(verification_df)

assert verification_df["prediction_match"].all()
assert verification_df["probability_match"].all()


# ============================================================
# 4. SIFIR UZAKLIK VE AGIRLIKLI OYLAMA TESTI
# ============================================================

zero_model = BorsaIQKNN(
    n_neighbors=3,
    metric="euclidean",
    weights="distance"
)

zero_model.fit(
    np.array([[0, 0], [0, 0], [1, 1]]),
    np.array(["Dusus", "Yukselis", "Sabit"])
)

zero_probabilities = zero_model.predict_proba(
    [[0, 0]]
)[0]

zero_result = dict(
    zip(zero_model.classes_, zero_probabilities)
)

assert np.isclose(zero_result["Dusus"], 0.5)
assert np.isclose(zero_result["Yukselis"], 0.5)
assert np.isclose(zero_result["Sabit"], 0.0)

print("\nSifir uzaklik kontrolu: BASARILI")


# ============================================================
# 5. RAPORLAMA
# ============================================================

KNN_REPORT_DIR = ROOT / "reports" / "knn"

KNN_REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

verification_df.to_csv(
    KNN_REPORT_DIR / "knn_algorithm_verification.csv",
    index=False
)

distance_table.to_csv(
    KNN_REPORT_DIR / "knn_mathematical_example.csv",
    index=False
)

fig.savefig(
    KNN_REPORT_DIR / "knn_mathematical_example.png",
    dpi=150,
    bbox_inches="tight"
)

print("\n" + "=" * 60)
print("BORSAIQ - ASAMA 7.1 GENEL OZETI")
print("=" * 60)

print("Algoritma: K-Nearest Neighbors")
print("Uzaklik metrikleri: Oklid, Manhattan")
print("Oylama: Normal, uzaklik agirlikli")
print("Referans test sayisi:", len(verification_df))
print("Basarili tahmin testleri:",
      verification_df["prediction_match"].sum())

print("Basarili olasilik testleri:",
      verification_df["probability_match"].sum())

print("Matematiksel dogrulama: BASARILI")
print("Sifir uzaklik kontrolu: BASARILI")
print("Test verisi: Kullanilmadi")
print("Rapor klasoru:", KNN_REPORT_DIR)

print("\nTum kontroller: BASARILI")
print("ASAMA 7.1 - KNN ALGORITMASI TAMAMLANDI.")

# %% Cell 49
# ============================================================
# BORSAIQ - ASAMA 7.2
# KNN EGITIMI VE HIPERPARAMETRE OPTIMIZASYONU
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from time import perf_counter
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)

# ============================================================
# 1. EGITIM AYARLARI
# ============================================================

KNN_FEATURES = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

KNN_TARGET = "target_direction_1"

KNN_CLASSES = np.array([-1, 0, 1])

K_VALUES = [
    3, 5, 7, 11, 15,
    21, 31, 51, 75, 101
]

METRICS = ["euclidean", "manhattan"]

WEIGHT_TYPES = ["uniform", "distance"]

ASSETS = [
    "brent",
    "eur_try",
    "gold",
    "silver",
    "usd_try",
    "wti"
]

knn_results = []
knn_optimization_results = []
knn_models = {}
knn_scalers = {}
knn_confusion_matrices = {}
knn_validation_predictions = {}

total_start = perf_counter()

print("KNN EGITIM AYARLARI")
print("Varlik sayisi:", len(ASSETS))
print("Ozellik sayisi:", len(KNN_FEATURES))
print("K degerleri:", K_VALUES)
print("Uzaklik metrikleri:", METRICS)
print("Oylama yontemleri:", WEIGHT_TYPES)

print(
    "Toplam konfigurasyon:",
    len(ASSETS)
    * len(K_VALUES)
    * len(METRICS)
    * len(WEIGHT_TYPES)
)

# ============================================================
# 2. VERI KONTROLLERI
# ============================================================

required_columns = (
    ["asset", "date", KNN_TARGET]
    + KNN_FEATURES
)

for dataset_name, dataset in [
    ("Egitim", train_data),
    ("Dogrulama", validation_data)
]:

    missing_columns = [
        c for c in required_columns
        if c not in dataset.columns
    ]

    assert not missing_columns, (
        f"{dataset_name} eksik sutunlar: "
        f"{missing_columns}"
    )

print("\nVeri sutunlari kontrolu: BASARILI")


# ============================================================
# 3. ONCEDEN HESAPLANAN KOMSULARLA TAHMIN
# ============================================================

def knn_predict_cached(
    distances,
    indices,
    y_train,
    k,
    weights
):

    selected_distances = distances[:, :k]
    selected_indices = indices[:, :k]

    neighbor_labels = y_train[selected_indices]

    if weights == "uniform":

        vote_weights = np.ones_like(
            selected_distances,
            dtype=float
        )

    else:

        zero_mask = selected_distances == 0

        has_zero = zero_mask.any(
            axis=1,
            keepdims=True
        )

        inverse_distances = np.divide(
            1.0,
            selected_distances,
            out=np.zeros_like(
                selected_distances
            ),
            where=selected_distances > 0
        )

        vote_weights = np.where(
            has_zero,
            zero_mask.astype(float),
            inverse_distances
        )

    votes = np.column_stack([
        np.sum(
            vote_weights
            * (neighbor_labels == label),
            axis=1
        )
        for label in KNN_CLASSES
    ])

    probabilities = (
        votes / votes.sum(
            axis=1,
            keepdims=True
        )
    )

    predictions = KNN_CLASSES[
        np.argmax(probabilities, axis=1)
    ]

    return predictions, probabilities


# ============================================================
# 4. VARLIK BAZINDA MODEL EGITIMI
# ============================================================

for asset in ASSETS:

    asset_start = perf_counter()

    print("\n" + "=" * 60)
    print(asset.upper(), "EGITILIYOR")
    print("=" * 60)

    asset_train = train_data.loc[
        train_data["asset"] == asset
    ].copy()

    asset_validation = validation_data.loc[
        validation_data["asset"] == asset
    ].copy()

    asset_train = asset_train.sort_values("date")
    asset_validation = asset_validation.sort_values("date")

    assert len(asset_train) > max(K_VALUES)
    assert len(asset_validation) > 0

    assert (
        pd.to_datetime(asset_train["date"]).max()
        <
        pd.to_datetime(asset_validation["date"]).min()
    ), "Kronolojik veri ayrimi hatasi."

    X_train = asset_train[
        KNN_FEATURES
    ].to_numpy(dtype=float)

    X_validation = asset_validation[
        KNN_FEATURES
    ].to_numpy(dtype=float)

    y_train = asset_train[
        KNN_TARGET
    ].to_numpy()

    y_validation = asset_validation[
        KNN_TARGET
    ].to_numpy()

    assert np.isfinite(X_train).all()
    assert np.isfinite(X_validation).all()

    assert np.isin(y_train, KNN_CLASSES).all()
    assert np.isin(y_validation, KNN_CLASSES).all()

    y_train = y_train.astype(int)
    y_validation = y_validation.astype(int)

    assert set(y_train) == set(KNN_CLASSES)

    print("Egitim kaydi:", len(X_train))
    print("Dogrulama kaydi:", len(X_validation))

    # StandardScaler yalnizca egitimden ogrenilir.

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    X_validation_scaled = scaler.transform(
        X_validation
    )

    knn_scalers[asset] = scaler

    # Temel model: egitimdeki cogunluk sinifi

    unique_labels, label_counts = np.unique(
        y_train,
        return_counts=True
    )

    majority_class = unique_labels[
        np.argmax(label_counts)
    ]

    baseline_predictions = np.full(
        len(y_validation),
        majority_class
    )

    baseline_accuracy = accuracy_score(
        y_validation,
        baseline_predictions
    )

    baseline_balanced_accuracy = (
        balanced_accuracy_score(
            y_validation,
            baseline_predictions
        )
    )

    baseline_macro_f1 = f1_score(
        y_validation,
        baseline_predictions,
        labels=KNN_CLASSES,
        average="macro",
        zero_division=0
    )

    asset_optimization = []

    best_result = None
    best_key = None
    best_predictions = None
    best_probabilities = None

    # Her uzaklik metrigi icin komsular bir kez bulunur.

    for metric in METRICS:

        print("Uzaklik metrigi:", metric)

        metric_start = perf_counter()

        search_model = BorsaIQKNN(
            n_neighbors=max(K_VALUES),
            metric=metric,
            weights="uniform",
            batch_size=256
        )

        search_model.fit(
            X_train_scaled,
            y_train
        )

        distances, indices = (
            search_model.kneighbors(
                X_validation_scaled
            )
        )

        search_seconds = (
            perf_counter() - metric_start
        )

        for weights in WEIGHT_TYPES:

            for k in K_VALUES:

                predictions, probabilities = (
                    knn_predict_cached(
                        distances,
                        indices,
                        y_train,
                        k,
                        weights
                    )
                )

                accuracy = accuracy_score(
                    y_validation,
                    predictions
                )

                balanced_accuracy = (
                    balanced_accuracy_score(
                        y_validation,
                        predictions
                    )
                )

                macro_f1 = f1_score(
                    y_validation,
                    predictions,
                    labels=KNN_CLASSES,
                    average="macro",
                    zero_division=0
                )

                result = {
                    "asset": asset,
                    "k": k,
                    "metric": metric,
                    "weights": weights,
                    "validation_accuracy": accuracy,
                    "validation_balanced_accuracy":
                        balanced_accuracy,
                    "validation_macro_f1": macro_f1,
                    "neighbor_search_seconds":
                        search_seconds
                }

                asset_optimization.append(result)

                knn_optimization_results.append(
                    result.copy()
                )

                # Once Macro F1, sonra Balanced Accuracy.
                # Esitlik halinde daha buyuk K tercih edilir.

                selection_key = (
                    macro_f1,
                    balanced_accuracy,
                    accuracy,
                    k
                )

                if (
                    best_key is None
                    or selection_key > best_key
                ):

                    best_key = selection_key
                    best_result = result.copy()

                    best_predictions = (
                        predictions.copy()
                    )

                    best_probabilities = (
                        probabilities.copy()
                    )

    # En iyi konfigurasyonla final KNN modeli

    final_model = BorsaIQKNN(
        n_neighbors=best_result["k"],
        metric=best_result["metric"],
        weights=best_result["weights"],
        batch_size=256
    )

    final_model.fit(
        X_train_scaled,
        y_train
    )

    final_predictions = final_model.predict(
        X_validation_scaled
    )

    final_probabilities = (
        final_model.predict_proba(
            X_validation_scaled
        )
    )

    # Hizlandirilmis optimizasyonun dogrulanmasi

    assert np.array_equal(
        final_predictions,
        best_predictions
    )

    assert np.allclose(
        final_probabilities,
        best_probabilities
    )

    knn_models[asset] = final_model

    knn_confusion_matrices[asset] = (
        confusion_matrix(
            y_validation,
            final_predictions,
            labels=KNN_CLASSES
        )
    )

    knn_validation_predictions[asset] = (
        pd.DataFrame({
            "date": asset_validation[
                "date"
            ].to_numpy(),
            "asset": asset,
            "actual": y_validation,
            "predicted": final_predictions,
            "vote_down": final_probabilities[:, 0],
            "vote_flat": final_probabilities[:, 1],
            "vote_up": final_probabilities[:, 2]
        })
    )

    best_result.update({
        "train_samples": len(X_train),
        "validation_samples": len(X_validation),
        "baseline_accuracy": baseline_accuracy,
        "baseline_balanced_accuracy":
            baseline_balanced_accuracy,
        "baseline_macro_f1": baseline_macro_f1,
        "accuracy_gain_pp": (
            best_result["validation_accuracy"]
            - baseline_accuracy
        ) * 100,
        "macro_f1_gain": (
            best_result["validation_macro_f1"]
            - baseline_macro_f1
        ),
        "total_seconds":
            perf_counter() - asset_start
    })

    knn_results.append(best_result)

    print("\nEn iyi K:", best_result["k"])
    print("Metrik:", best_result["metric"])
    print("Oylama:", best_result["weights"])

    print(
        "Accuracy:",
        round(
            best_result["validation_accuracy"],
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
        round(baseline_macro_f1, 4)
    )

    print("Model kontrolu: BASARILI")


# ============================================================
# 5. SONUC TABLOLARI
# ============================================================

knn_results_df = pd.DataFrame(
    knn_results
)

knn_optimization_df = pd.DataFrame(
    knn_optimization_results
)

print("\nKNN MODEL SONUCLARI")

display(
    knn_results_df.round(4)
)

print("\nKNN OPTIMIZASYON SONUCLARI")

display(
    knn_optimization_df.round(4)
)

print("\nVARLIK BAZINDA EN IYI K DEGERLERI")

display(
    knn_results_df[[
        "asset",
        "k",
        "metric",
        "weights",
        "validation_accuracy",
        "validation_balanced_accuracy",
        "validation_macro_f1",
        "baseline_macro_f1"
    ]].round(4)
)


# ============================================================
# 6. K OPTIMIZASYONU GRAFIKLERI
# ============================================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(20, 11)
)

for ax, asset in zip(
    axes.flat,
    ASSETS
):

    subset = knn_optimization_df.loc[
        knn_optimization_df["asset"] == asset
    ]

    for metric in METRICS:

        for weights in WEIGHT_TYPES:

            curve = subset.loc[
                (subset["metric"] == metric)
                &
                (subset["weights"] == weights)
            ].sort_values("k")

            ax.plot(
                curve["k"],
                curve["validation_macro_f1"],
                marker="o",
                label=f"{metric} - {weights}"
            )

    best = knn_results_df.loc[
        knn_results_df["asset"] == asset
    ].iloc[0]

    ax.axvline(
        best["k"],
        color="red",
        linestyle="--",
        label=f"Secilen K={best['k']}"
    )

    ax.axhline(
        best["baseline_macro_f1"],
        color="gray",
        linestyle=":",
        label="Temel model"
    )

    ax.set_title(asset.upper())
    ax.set_xlabel("K degeri")
    ax.set_ylabel("Macro F1")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

fig.suptitle(
    "BorsaIQ - KNN Parametre Optimizasyonu",
    fontsize=17
)

plt.tight_layout()

fig.savefig(
    KNN_REPORT_DIR / "knn_k_optimization.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 7. EN IYI K DEGERLERI
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 5)
)

bars = ax.bar(
    knn_results_df["asset"].str.upper(),
    knn_results_df["k"],
    color="steelblue"
)

ax.bar_label(bars)

ax.set_title(
    "KNN - Varlik Bazinda Secilen K Degerleri"
)

ax.set_ylabel("Optimum K")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

fig.savefig(
    KNN_REPORT_DIR / "knn_best_k_values.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 8. RAPORLAMA
# ============================================================

knn_results_df.to_csv(
    KNN_REPORT_DIR / "knn_model_results.csv",
    index=False
)

knn_optimization_df.to_csv(
    KNN_REPORT_DIR / "knn_optimization_results.csv",
    index=False
)

all_knn_predictions = pd.concat(
    knn_validation_predictions.values(),
    ignore_index=True
)

all_knn_predictions.to_csv(
    KNN_REPORT_DIR / "knn_validation_predictions.csv",
    index=False
)


# ============================================================
# 9. FINAL KONTROLLERI
# ============================================================

assert len(knn_results_df) == 6

assert len(knn_optimization_df) == 240

assert len(knn_models) == 6

assert len(knn_scalers) == 6

assert len(knn_confusion_matrices) == 6

assert np.isfinite(
    knn_results_df[
        "validation_macro_f1"
    ]
).all()

assert np.allclose(
    all_knn_predictions[[
        "vote_down",
        "vote_flat",
        "vote_up"
    ]].sum(axis=1),
    1.0
)

print("\n" + "=" * 60)
print("BORSAIQ - ASAMA 7.2 GENEL OZETI")
print("=" * 60)

print("Secilen model:", len(knn_results_df))

print(
    "Denenen konfigurasyon:",
    len(knn_optimization_df)
)

print(
    "Toplam egitim kaydi:",
    knn_results_df["train_samples"].sum()
)

print(
    "Toplam dogrulama kaydi:",
    knn_results_df["validation_samples"].sum()
)

print(
    "Ortalama Accuracy (%):",
    round(
        knn_results_df[
            "validation_accuracy"
        ].mean() * 100,
        4
    )
)

print(
    "Ortalama Balanced Accuracy (%):",
    round(
        knn_results_df[
            "validation_balanced_accuracy"
        ].mean() * 100,
        4
    )
)

print(
    "Ortalama Macro F1:",
    round(
        knn_results_df[
            "validation_macro_f1"
        ].mean(),
        4
    )
)

print(
    "Macro F1 ile temel modeli gecen:",
    (knn_results_df["macro_f1_gain"] > 0).sum(),
    "/ 6"
)

print(
    "Toplam islem suresi (saniye):",
    round(perf_counter() - total_start, 2)
)

print("Olusturulan CSV: 3")
print("Olusturulan grafik: 2")
print("Test verisi: Kullanilmadi")
print("Rapor klasoru:", KNN_REPORT_DIR)

print("\nTum kontroller: BASARILI")
print("ASAMA 7.2 - KNN EGITIMI TAMAMLANDI.")

# %% Cell 50
print("EGITIM VERISI")
print("Boyut:", train_data.shape)
print(train_data["asset"].value_counts())
print(train_data["asset"].unique())

print("\nDOGRULAMA VERISI")
print("Boyut:", validation_data.shape)
print(validation_data["asset"].value_counts())
print(validation_data["asset"].unique())

print("\nHEDEF DEGISKEN")
print(train_data["target_direction_1"].value_counts())

print("\nBRENT KONTROLU")
print(
    "Egitim:",
    len(train_data[train_data["asset"] == "brent"])
)
print(
    "Dogrulama:",
    len(validation_data[validation_data["asset"] == "brent"])
)

# %% Cell 51
from pathlib import Path
import pandas as pd

print("KAYITLI VERI DOSYALARI")

for path in sorted(Path(PROCESSED).rglob("*")):
    if path.suffix in [".csv", ".parquet"]:
        print(path.name)

print("\nBELLEKTEKI VERI SETLERI")

for name, obj in list(globals().items()):
    if isinstance(obj, pd.DataFrame):
        if "asset" in obj.columns:
            print(
                name,
                "| Boyut:", obj.shape,
                "| Varlik sayisi:", obj["asset"].nunique()
            )

# %% Cell 52
# KNN egitim ve dogrulama verilerini geri yukle

train_data = cluster_train.copy()
validation_data = cluster_validation.copy()

print("EGITIM VERISI")
print(train_data.groupby("asset").size())

print("\nDOGRULAMA VERISI")
print(validation_data.groupby("asset").size())

print("\nVERI KONTROLLERI")

assert train_data["asset"].nunique() == 6
assert validation_data["asset"].nunique() == 6

assert train_data.groupby("asset").size().min() > 101

for asset_name in train_data["asset"].unique():
    tr = train_data[train_data["asset"] == asset_name]
    va = validation_data[validation_data["asset"] == asset_name]

    assert pd.to_datetime(tr["date"]).max() < pd.to_datetime(va["date"]).min()

print("Varlik kontrolu: BASARILI")
print("Egitim kayit kontrolu: BASARILI")
print("Kronolojik kontrol: BASARILI")
print("Test verisi: Kullanilmadi")

# %% Cell 53
# ============================================================
# BORSAIQ - ASAMA 7.3
# KNN PERFORMANS ANALIZI VE ALGORITMA KARSILASTIRMASI
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

from IPython.display import display

REPORT_DIR = Path(
    "/content/drive/MyDrive/BorsaIQ/reports/knn"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

ASSET_NAMES = {
    "brent": "Brent Petrol",
    "eur_try": "Euro/TL",
    "gold": "Altin",
    "silver": "Gumus",
    "usd_try": "Dolar/TL",
    "wti": "WTI Petrol"
}

ASSET_ORDER = list(ASSET_NAMES.keys())

CLASS_VALUES = [-1, 0, 1]
CLASS_NAMES = ["Dusus", "Sabit", "Yukselis"]

ALGORITHM_ORDER = [
    "ID3",
    "C4.5",
    "Gini",
    "Twoing",
    "KNN"
]

METRIC_COLUMNS = [
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_macro_f1"
]

print("=" * 65)
print("BORSAIQ - ASAMA 7.3")
print("=" * 65)


# ============================================================
# 1. MEVCUT SONUCLARIN KONTROLU
# ============================================================

assert len(knn_results_df) == 6
assert len(all_tree_results) == 24
assert len(knn_optimization_df) == 240

assert knn_results_df["asset"].nunique() == 6
assert all_tree_results["asset"].nunique() == 6

assert not knn_results_df.duplicated(
    subset=["asset"]
).any()

assert not all_tree_results.duplicated(
    subset=["asset", "algorithm"]
).any()

print("\nMevcut KNN modelleri: 6")
print("Mevcut karar agaci modelleri: 24")
print("Toplam model: 30")
print("Yeni model egitimi: YOK")
print("Mevcut sonuc kontrolu: BASARILI")


# ============================================================
# 2. KNN DOGRULAMA TAHMINLERINI HAZIRLA
# ============================================================

prediction_df = all_knn_predictions.copy()

required_columns = [
    "asset",
    "date",
    "actual",
    "predicted"
]

assert set(required_columns).issubset(
    prediction_df.columns
)

prediction_df["date"] = pd.to_datetime(
    prediction_df["date"]
)

prediction_df["actual"] = pd.to_numeric(
    prediction_df["actual"],
    errors="raise"
)

prediction_df["predicted"] = pd.to_numeric(
    prediction_df["predicted"],
    errors="raise"
)

assert prediction_df["actual"].isin(
    CLASS_VALUES
).all()

assert prediction_df["predicted"].isin(
    CLASS_VALUES
).all()

prediction_df["actual"] = (
    prediction_df["actual"].astype(int)
)

prediction_df["predicted"] = (
    prediction_df["predicted"].astype(int)
)

assert len(prediction_df) == 5324

assert not prediction_df.duplicated(
    subset=["asset", "date"]
).any()

print("\nDogrulama tahmin sayisi:", len(prediction_df))
print("Tahmin verisi kontrolu: BASARILI")


# ============================================================
# 3. CONFUSION MATRIX VE SINIF BAZINDA PERFORMANS
# ============================================================

class_records = []
matrix_records = []
metric_records = []

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 11)
)

for ax, asset in zip(
    axes.flatten(),
    ASSET_ORDER
):

    asset_predictions = prediction_df[
        prediction_df["asset"] == asset
    ].sort_values("date")

    y_true = asset_predictions["actual"].to_numpy()
    y_pred = asset_predictions["predicted"].to_numpy()

    expected_count = int(
        knn_results_df.loc[
            knn_results_df["asset"] == asset,
            "validation_samples"
        ].iloc[0]
    )

    assert len(y_true) == expected_count

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_VALUES
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_VALUES,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    for class_value, class_name in zip(
        CLASS_VALUES,
        CLASS_NAMES
    ):

        class_records.append({
            "asset": asset,
            "class_value": class_value,
            "class_name": class_name,
            "precision": report[class_name]["precision"],
            "recall": report[class_name]["recall"],
            "f1_score": report[class_name]["f1-score"],
            "support": int(report[class_name]["support"]),
            "predicted_count": int(
                np.sum(y_pred == class_value)
            )
        })

    for i, actual_class in enumerate(CLASS_NAMES):
        for j, predicted_class in enumerate(CLASS_NAMES):

            matrix_records.append({
                "asset": asset,
                "actual_class": actual_class,
                "predicted_class": predicted_class,
                "count": int(cm[i, j])
            })

    accuracy = accuracy_score(y_true, y_pred)

    balanced_accuracy = balanced_accuracy_score(
        y_true, y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=CLASS_VALUES,
        average="macro",
        zero_division=0
    )

    metric_records.append({
        "asset": asset,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "correct_predictions": int(np.trace(cm)),
        "incorrect_predictions": int(
            cm.sum() - np.trace(cm)
        ),
        "total_predictions": int(cm.sum())
    })

    # Onceki egitim metriklerini yeniden dogrula

    previous_result = knn_results_df.loc[
        knn_results_df["asset"] == asset
    ].iloc[0]

    assert np.isclose(
        accuracy,
        previous_result["validation_accuracy"],
        atol=0.0001
    )

    assert np.isclose(
        balanced_accuracy,
        previous_result["validation_balanced_accuracy"],
        atol=0.0001
    )

    assert np.isclose(
        macro_f1,
        previous_result["validation_macro_f1"],
        atol=0.0001
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax
    )

    ax.set_title(
        f"{ASSET_NAMES[asset]}\n"
        f"Macro F1: {macro_f1:.4f}"
    )

    ax.set_xlabel("Tahmin edilen sinif")
    ax.set_ylabel("Gercek sinif")

fig.suptitle(
    "BorsaIQ - KNN Confusion Matrix",
    fontsize=19
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "knn_confusion_matrices.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

knn_class_report_df = pd.DataFrame(class_records)

knn_matrix_df = pd.DataFrame(matrix_records)

knn_metric_check_df = pd.DataFrame(metric_records)

print("\nKNN SINIF BAZINDA PERFORMANS")

display(
    knn_class_report_df.round(4)
)

print("\nKNN TAHMIN DOGRULAMA SONUCLARI")

display(
    knn_metric_check_df.round(4)
)

print("\nOnceki egitim metrikleriyle uyum: BASARILI")


# ============================================================
# 4. SINIF DENGESIZLIGI ANALIZI
# ============================================================

knn_class_distribution_df = (
    knn_class_report_df[
        [
            "asset",
            "class_name",
            "support",
            "predicted_count",
            "recall",
            "f1_score"
        ]
    ].copy()
)

knn_class_distribution_df["actual_ratio"] = (
    knn_class_distribution_df["support"]
    /
    knn_class_distribution_df.groupby(
        "asset"
    )["support"].transform("sum")
)

knn_class_distribution_df["predicted_ratio"] = (
    knn_class_distribution_df["predicted_count"]
    /
    knn_class_distribution_df.groupby(
        "asset"
    )["predicted_count"].transform("sum")
)

print("\nSINIF DAGILIMI")

display(
    knn_class_distribution_df.round(4)
)

print("\nSABIT SINIFI PERFORMANSI")

flat_results = knn_class_report_df[
    knn_class_report_df["class_name"] == "Sabit"
]

display(flat_results.round(4))


# ============================================================
# 5. SINIF BAZINDA F1 GRAFIGI
# ============================================================

class_f1_pivot = knn_class_report_df.pivot(
    index="asset",
    columns="class_name",
    values="f1_score"
)

class_f1_pivot = class_f1_pivot.reindex(
    index=ASSET_ORDER,
    columns=CLASS_NAMES
)

fig, ax = plt.subplots(figsize=(11, 6))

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
    "BorsaIQ - KNN Sinif Bazinda F1 Skorlari"
)

ax.set_xlabel("Sinif")
ax.set_ylabel("Varlik")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "knn_class_f1_heatmap.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ============================================================
# 6. KARAR AGACLARI VE KNN SONUCLARINI BIRLESTIR
# ============================================================

comparison_columns = [
    "asset",
    "algorithm",
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_macro_f1",
    "baseline_accuracy",
    "baseline_balanced_accuracy",
    "baseline_macro_f1"
]

tree_comparison = all_tree_results[
    comparison_columns
].copy()

# Algoritma isimlerini standartlastir

algorithm_aliases = {
    "id3": "ID3",
    "c4.5": "C4.5",
    "c45": "C4.5",
    "c4_5": "C4.5",
    "gini": "Gini",
    "twoing": "Twoing"
}

tree_comparison["algorithm"] = (
    tree_comparison["algorithm"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(algorithm_aliases)
)

assert tree_comparison["algorithm"].notna().all()

knn_comparison = knn_results_df.copy()
knn_comparison["algorithm"] = "KNN"

knn_comparison = knn_comparison[
    comparison_columns
]

all_algorithm_results = pd.concat(
    [
        tree_comparison,
        knn_comparison
    ],
    ignore_index=True
)

assert len(all_algorithm_results) == 30

assert all_algorithm_results[
    "algorithm"
].nunique() == 5

assert (
    all_algorithm_results.groupby(
        "algorithm"
    )["asset"].nunique() == 6
).all()

assert not all_algorithm_results.duplicated(
    subset=["asset", "algorithm"]
).any()


# ============================================================
# 7. TEMEL MODEL UYUM KONTROLU
# ============================================================

baseline_columns = [
    "baseline_accuracy",
    "baseline_balanced_accuracy",
    "baseline_macro_f1"
]

for asset in ASSET_ORDER:

    asset_results = all_algorithm_results[
        all_algorithm_results["asset"] == asset
    ]

    for column in baseline_columns:

        difference = (
            asset_results[column].max()
            -
            asset_results[column].min()
        )

        assert difference < 0.0002, (
            f"Temel model uyumsuzlugu: "
            f"{asset} - {column}"
        )

all_algorithm_results["macro_f1_gain"] = (
    all_algorithm_results["validation_macro_f1"]
    -
    all_algorithm_results["baseline_macro_f1"]
)

all_algorithm_results["accuracy_gain_pp"] = (
    all_algorithm_results["validation_accuracy"]
    -
    all_algorithm_results["baseline_accuracy"]
) * 100

all_algorithm_results["beats_baseline_f1"] = (
    all_algorithm_results["macro_f1_gain"] > 0
)

all_algorithm_results["beats_baseline_accuracy"] = (
    all_algorithm_results["accuracy_gain_pp"] > 0
)

print("\nTemel model metrik uyumu: BASARILI")

print(
    "Not: Metrik ve kayit sayisi uyumu, "
    "karar agaci tahmin tarihlerinin birebir "
    "ayni oldugunu tek basina kanitlamaz."
)


# ============================================================
# 8. ALGORITMALARIN GENEL SIRALAMASI
# ============================================================

algorithm_summary_df = (
    all_algorithm_results
    .groupby("algorithm", as_index=False)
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

        mean_baseline_macro_f1=(
            "baseline_macro_f1", "mean"
        ),

        mean_macro_f1_gain=(
            "macro_f1_gain", "mean"
        ),

        baseline_f1_wins=(
            "beats_baseline_f1", "sum"
        ),

        baseline_accuracy_wins=(
            "beats_baseline_accuracy", "sum"
        )
    )
    .sort_values(
        "mean_macro_f1",
        ascending=False
    )
    .reset_index(drop=True)
)

algorithm_summary_df.insert(
    0,
    "rank",
    np.arange(1, len(algorithm_summary_df) + 1)
)

print("\nALGORITMALARIN GENEL SIRALAMASI")

display(
    algorithm_summary_df.round(4)
)


# ============================================================
# 9. VARLIK BAZINDA EN IYI ALGORITMALAR
# ============================================================

best_algorithm_by_asset = (
    all_algorithm_results
    .sort_values(
        [
            "asset",
            "validation_macro_f1",
            "validation_balanced_accuracy",
            "validation_accuracy"
        ],
        ascending=[
            True,
            False,
            False,
            False
        ]
    )
    .groupby("asset", as_index=False)
    .head(1)
    .reset_index(drop=True)
)

print("\nVARLIK BAZINDA EN IYI ALGORITMALAR")

display(
    best_algorithm_by_asset[
        [
            "asset",
            "algorithm",
            "validation_accuracy",
            "validation_balanced_accuracy",
            "validation_macro_f1",
            "baseline_macro_f1",
            "macro_f1_gain"
        ]
    ].round(4)
)

winner_counts = (
    best_algorithm_by_asset["algorithm"]
    .value_counts()
    .reindex(
        ALGORITHM_ORDER,
        fill_value=0
    )
)

print("\nALGORITMALARIN LIDERLIK SAYILARI")

print(winner_counts)


# ============================================================
# 10. KNN VE EN IYI KARAR AGACI KARSILASTIRMASI
# ============================================================

best_tree_results = (
    tree_comparison
    .sort_values(
        [
            "asset",
            "validation_macro_f1",
            "validation_balanced_accuracy",
            "validation_accuracy"
        ],
        ascending=[
            True,
            False,
            False,
            False
        ]
    )
    .groupby("asset", as_index=False)
    .head(1)
)

knn_vs_tree_df = knn_comparison[
    [
        "asset",
        "validation_macro_f1",
        "validation_accuracy"
    ]
].merge(
    best_tree_results[
        [
            "asset",
            "algorithm",
            "validation_macro_f1",
            "validation_accuracy"
        ]
    ],
    on="asset",
    suffixes=("_knn", "_tree"),
    validate="one_to_one"
)

knn_vs_tree_df = knn_vs_tree_df.rename(
    columns={
        "algorithm": "best_tree_algorithm"
    }
)

knn_vs_tree_df["macro_f1_difference"] = (
    knn_vs_tree_df["validation_macro_f1_knn"]
    -
    knn_vs_tree_df["validation_macro_f1_tree"]
)

knn_vs_tree_df["winner"] = np.where(
    np.isclose(
        knn_vs_tree_df["macro_f1_difference"],
        0,
        atol=1e-8
    ),
    "Esit",
    np.where(
        knn_vs_tree_df["macro_f1_difference"] > 0,
        "KNN",
        knn_vs_tree_df["best_tree_algorithm"]
    )
)

print("\nKNN VE EN IYI KARAR AGACI")

display(knn_vs_tree_df.round(4))


# ============================================================
# 11. GENEL ALGORITMA KARSILASTIRMA GRAFIGI
# ============================================================

plot_summary = algorithm_summary_df.set_index(
    "algorithm"
)

fig, ax = plt.subplots(figsize=(13, 7))

plot_summary[
    [
        "mean_accuracy",
        "mean_balanced_accuracy",
        "mean_macro_f1"
    ]
].plot(
    kind="bar",
    ax=ax,
    width=0.75,
    color=[
        "#4477AA",
        "#EE9944",
        "#228855"
    ]
)

ax.set_title(
    "BorsaIQ - Algoritmalarin Genel Performansi",
    fontsize=16
)

ax.set_xlabel("Algoritma")
ax.set_ylabel("Performans skoru")
ax.set_ylim(0, 1)

ax.legend([
    "Accuracy",
    "Balanced Accuracy",
    "Macro F1"
])

ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.25)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "algorithm_performance_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ============================================================
# 12. VARLIK VE ALGORITMA BAZINDA MACRO F1
# ============================================================

algorithm_f1_pivot = all_algorithm_results.pivot(
    index="asset",
    columns="algorithm",
    values="validation_macro_f1"
)

algorithm_f1_pivot = algorithm_f1_pivot.reindex(
    index=ASSET_ORDER,
    columns=ALGORITHM_ORDER
)

fig, ax = plt.subplots(figsize=(12, 7))

sns.heatmap(
    algorithm_f1_pivot,
    annot=True,
    fmt=".4f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1,
    linewidths=0.5,
    ax=ax
)

ax.set_title(
    "BorsaIQ - Varlik ve Algoritma Bazinda Macro F1",
    fontsize=15
)

ax.set_xlabel("Algoritma")
ax.set_ylabel("Varlik")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "asset_algorithm_f1_heatmap.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ============================================================
# 13. KNN VE EN IYI KARAR AGACI GRAFIGI
# ============================================================

fig, ax = plt.subplots(figsize=(13, 6))

x = np.arange(len(knn_vs_tree_df))
width = 0.35

bars1 = ax.bar(
    x - width / 2,
    knn_vs_tree_df["validation_macro_f1_knn"],
    width,
    label="KNN",
    color="#228855"
)

bars2 = ax.bar(
    x + width / 2,
    knn_vs_tree_df["validation_macro_f1_tree"],
    width,
    label="En iyi karar agaci",
    color="#4477AA"
)

ax.set_xticks(x)

ax.set_xticklabels([
    ASSET_NAMES[asset]
    for asset in knn_vs_tree_df["asset"]
])

ax.set_title(
    "BorsaIQ - KNN ve En Iyi Karar Agaci"
)

ax.set_ylabel("Macro F1")
ax.set_ylim(0, 0.6)

ax.bar_label(
    bars1,
    fmt="%.4f",
    padding=3
)

ax.bar_label(
    bars2,
    fmt="%.4f",
    padding=3
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "knn_vs_best_tree.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ============================================================
# 14. RAPORLARI KAYDET
# ============================================================

reports = {
    "knn_classification_report.csv":
        knn_class_report_df,

    "knn_confusion_matrix_values.csv":
        knn_matrix_df,

    "knn_metric_verification.csv":
        knn_metric_check_df,

    "knn_class_distribution.csv":
        knn_class_distribution_df,

    "all_algorithm_comparison.csv":
        all_algorithm_results,

    "algorithm_summary.csv":
        algorithm_summary_df,

    "best_algorithm_by_asset.csv":
        best_algorithm_by_asset,

    "knn_vs_best_tree.csv":
        knn_vs_tree_df
}

for filename, dataframe in reports.items():

    dataframe.to_csv(
        REPORT_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

    print("Kaydedildi:", filename)

graph_files = [
    "knn_confusion_matrices.png",
    "knn_class_f1_heatmap.png",
    "algorithm_performance_comparison.png",
    "asset_algorithm_f1_heatmap.png",
    "knn_vs_best_tree.png"
]

for filename in list(reports.keys()) + graph_files:

    assert (REPORT_DIR / filename).exists()

    assert (REPORT_DIR / filename).stat().st_size > 0


# ============================================================
# 15. FINAL KONTROLLERI
# ============================================================

assert len(knn_class_report_df) == 18
assert len(knn_matrix_df) == 54
assert len(knn_metric_check_df) == 6
assert len(all_algorithm_results) == 30
assert len(algorithm_summary_df) == 5
assert len(best_algorithm_by_asset) == 6

assert knn_metric_check_df[
    "total_predictions"
].sum() == 5324

assert knn_matrix_df["count"].sum() == 5324

assert knn_class_report_df[
    "support"
].sum() == 5324

best_algorithm = algorithm_summary_df.iloc[0]

knn_summary = algorithm_summary_df.loc[
    algorithm_summary_df["algorithm"] == "KNN"
].iloc[0]

id3_summary = algorithm_summary_df.loc[
    algorithm_summary_df["algorithm"] == "ID3"
].iloc[0]

relative_gain = (
    (
        knn_summary["mean_macro_f1"]
        -
        id3_summary["mean_macro_f1"]
    )
    /
    id3_summary["mean_macro_f1"]
) * 100

print("\n" + "=" * 65)
print("BORSAIQ - ASAMA 7.3 GENEL OZETI")
print("=" * 65)

print("Karsilastirilan algoritma: 5")
print("Karsilastirilan model: 30")
print("Varlik sayisi: 6")
print("KNN dogrulama tahmini: 5324")

print(
    "En iyi genel algoritma:",
    best_algorithm["algorithm"]
)

print(
    "En iyi ortalama Macro F1:",
    round(best_algorithm["mean_macro_f1"], 4)
)

print(
    "KNN ortalama Macro F1:",
    round(knn_summary["mean_macro_f1"], 4)
)

print(
    "KNN - ID3 goreli Macro F1 farki (%):",
    round(relative_gain, 4)
)

print(
    "KNN liderlik sayisi:",
    int(winner_counts["KNN"]),
    "/ 6"
)

print(
    "KNN dogru tahmin:",
    knn_metric_check_df[
        "correct_predictions"
    ].sum()
)

print(
    "KNN yanlis tahmin:",
    knn_metric_check_df[
        "incorrect_predictions"
    ].sum()
)

print("Olusturulan CSV:", len(reports))
print("Olusturulan grafik:", len(graph_files))
print("Yeni model egitimi: YOK")
print("Test verisi: Kullanilmadi")
print("Rapor klasoru:", REPORT_DIR)

print("\nTum kontroller: BASARILI")
print("ASAMA 7.3 - KNN PERFORMANS ANALIZI TAMAMLANDI.")
