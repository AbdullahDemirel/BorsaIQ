# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 34

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.preprocessing import StandardScaler

ROOT = Path("/content/drive/MyDrive/BorsaIQ")

CLUSTER_REPORTS = ROOT / "reports/clustering"
CLUSTER_REPORTS.mkdir(parents=True, exist_ok=True)

# 1. Özellik verilerini yükle
cluster_data = pd.read_csv(
    ROOT / "data/processed/borsaiq_features.csv",
    parse_dates=["date"]
)

# 2. Kümeleme özellikleri
cluster_columns = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

# 3. Negatif fiyat içeren getiri pencerelerini düzelt
for period in [1, 5, 20]:

    positive_window = (
        cluster_data.groupby("asset")["value"]
        .transform(
            lambda s: s.rolling(
                period + 1,
                min_periods=period + 1
            ).min()
        ) > 0
    )

    cluster_data.loc[
        ~positive_window,
        f"return_{period}"
    ] = np.nan

# 4. Kronolojik veri grupları
cluster_train = cluster_data[
    cluster_data["split_1"] == "train"
].copy()

cluster_validation = cluster_data[
    cluster_data["split_1"] == "validation"
].copy()

cluster_test = cluster_data[
    cluster_data["split_1"] == "test"
].copy()

# 5. Eksik özellikleri temizle
cluster_train = cluster_train.dropna(
    subset=cluster_columns
)

cluster_validation = cluster_validation.dropna(
    subset=cluster_columns
)

cluster_test = cluster_test.dropna(
    subset=cluster_columns
)

# 6. Varlık bazında standardizasyon
cluster_scalers = {}
cluster_matrices = {}
cluster_summary_rows = []

for asset in sorted(
    cluster_train["asset"].unique()
):

    train_asset = cluster_train[
        cluster_train["asset"] == asset
    ].copy()

    val_asset = cluster_validation[
        cluster_validation["asset"] == asset
    ].copy()

    test_asset = cluster_test[
        cluster_test["asset"] == asset
    ].copy()

    scaler = StandardScaler()

    # Yalnızca eğitim verisinden öğren
    X_train = scaler.fit_transform(
        train_asset[cluster_columns]
    )

    X_val = scaler.transform(
        val_asset[cluster_columns]
    )

    X_test = scaler.transform(
        test_asset[cluster_columns]
    )

    cluster_scalers[asset] = scaler

    cluster_matrices[asset] = {
        "X_train": X_train,
        "X_validation": X_val,
        "X_test": X_test,
        "train_data": train_asset,
        "validation_data": val_asset,
        "test_data": test_asset
    }

    cluster_summary_rows.append({
        "Varlik": asset,
        "Egitim": len(X_train),
        "Dogrulama": len(X_val),
        "Test": len(X_test),
        "Ozellik_Sayisi": len(cluster_columns),
        "Egitim_Ortalama": np.abs(
            X_train.mean(axis=0)
        ).max(),
        "Egitim_Std": X_train.std(axis=0).mean()
    })

    assert np.isfinite(X_train).all()
    assert np.isfinite(X_val).all()
    assert np.isfinite(X_test).all()

    assert np.allclose(
        X_train.mean(axis=0), 0,
        atol=1e-8
    )

    assert np.allclose(
        X_train.std(axis=0), 1,
        atol=1e-8
    )

# 7. Sonuçları raporla
cluster_summary = pd.DataFrame(
    cluster_summary_rows
)

print("KÜMELEME VERİ HAZIRLIĞI")

print("Toplam varlık:",
      len(cluster_matrices))

print("Özellik sayısı:",
      len(cluster_columns))

print("Toplam eğitim kaydı:",
      len(cluster_train))

print("Toplam doğrulama kaydı:",
      len(cluster_validation))

print("Toplam test kaydı:",
      len(cluster_test))

print("\nVARLIK BAZINDA VERİ DAĞILIMI")

display(cluster_summary.round(6))

# 8. Altın örneği
gold_example = pd.DataFrame(
    cluster_matrices["gold"]["X_train"],
    columns=cluster_columns
)

print("\nALTIN - STANDARDİZE EDİLMİŞ VERİ")
display(gold_example.head(10).round(4))

# 9. Standardizasyon karşılaştırması
fig, axes = plt.subplots(
    1, 2, figsize=(15, 5)
)

cluster_matrices["gold"]["train_data"][
    cluster_columns
].boxplot(ax=axes[0], rot=45)

axes[0].set_title(
    "Altın - Standardizasyon Öncesi"
)

gold_example.boxplot(
    ax=axes[1], rot=45
)

axes[1].set_title(
    "Altın - Standardizasyon Sonrası"
)

plt.tight_layout()

plt.savefig(
    CLUSTER_REPORTS / "standardization.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# 10. Raporu kaydet
cluster_summary.to_csv(
    CLUSTER_REPORTS / "clustering_data_summary.csv",
    index=False
)

print("\nStandardizasyon kontrolleri: BAŞARILI")
print("Kümeleme veri hazırlığı tamamlandı.")

# %% Cell 35

import numpy as np
import pandas as pd

from time import perf_counter
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

# 1. Öklid uzaklığı
def euclidean_distances(X, centroids):

    return np.sqrt(
        np.sum(
            (X[:, None, :] -
             centroids[None, :, :]) ** 2,
            axis=2
        )
    )

# 2. K-Means++ merkez başlangıcı
def initialize_centroids(X, k, rng):

    centroids = [
        X[rng.integers(len(X))].copy()
    ]

    for _ in range(1, k):

        distances = euclidean_distances(
            X, np.array(centroids)
        )

        closest_squared = (
            distances.min(axis=1) ** 2
        )

        total = closest_squared.sum()

        if total == 0:
            index = rng.integers(len(X))
        else:
            probabilities = (
                closest_squared / total
            )

            index = rng.choice(
                len(X),
                p=probabilities
            )

        centroids.append(X[index].copy())

    return np.array(centroids)

# 3. Kendi K-Means algoritmamız
def custom_kmeans(
    X,
    k=3,
    max_iter=300,
    tolerance=1e-6,
    n_init=10,
    random_state=42
):

    X = np.asarray(X, dtype=float)

    if not 1 <= k <= len(X):
        raise ValueError("Geçersiz küme sayısı")

    rng = np.random.default_rng(random_state)

    best_result = None
    best_inertia = np.inf

    for run in range(n_init):

        centroids = initialize_centroids(
            X, k, rng
        )

        history = []

        for iteration in range(max_iter):

            distances = euclidean_distances(
                X, centroids
            )

            labels = np.argmin(
                distances, axis=1
            )

            new_centroids = centroids.copy()

            for cluster in range(k):

                members = X[labels == cluster]

                if len(members) > 0:

                    new_centroids[cluster] = (
                        members.mean(axis=0)
                    )

                else:

                    farthest = np.argmax(
                        distances.min(axis=1)
                    )

                    new_centroids[cluster] = (
                        X[farthest]
                    )

            shift = np.linalg.norm(
                new_centroids - centroids
            )

            centroids = new_centroids

            updated_distances = (
                euclidean_distances(
                    X, centroids
                )
            )

            inertia = np.sum(
                updated_distances.min(axis=1) ** 2
            )

            history.append(float(inertia))

            if shift < tolerance:
                break

        # Son merkezlere göre küme ataması
        distances = euclidean_distances(
            X, centroids
        )

        labels = np.argmin(
            distances, axis=1
        )

        inertia = np.sum(
            distances.min(axis=1) ** 2
        )

        if inertia < best_inertia:

            best_inertia = inertia

            best_result = {
                "centroids": centroids.copy(),
                "labels": labels.copy(),
                "inertia": float(inertia),
                "iterations": iteration + 1,
                "history": history
            }

    return best_result

# 4. Yeni kayıtları mevcut kümelere ata
def predict_clusters(X, centroids):

    distances = euclidean_distances(
        X, centroids
    )

    return np.argmin(distances, axis=1)

# 5. Küçük örnekle algoritmayı doğrula
X_example = np.array([
    [1, 1],
    [1, 2],
    [2, 1],
    [8, 8],
    [8, 9],
    [9, 8]
], dtype=float)

example_result = custom_kmeans(
    X_example,
    k=2
)

example_labels = example_result["labels"]

assert len(np.unique(example_labels)) == 2

assert len(
    np.unique(example_labels[:3])
) == 1

assert len(
    np.unique(example_labels[3:])
) == 1

assert example_labels[0] != example_labels[3]

assert np.isclose(
    example_result["inertia"],
    8 / 3
)

print("K-Means algoritma doğrulaması: BAŞARILI")

print("\nÖrnek küme merkezleri:")
print(example_result["centroids"])

# 6. Altı varlık için K-Means
INITIAL_K = 3

kmeans_results = {}
kmeans_summary_rows = []
centroid_rows = []

for asset, matrices in cluster_matrices.items():

    X_train = matrices["X_train"]

    start = perf_counter()

    result = custom_kmeans(
        X_train,
        k=INITIAL_K,
        n_init=10,
        random_state=42
    )

    elapsed = perf_counter() - start

    kmeans_results[asset] = result

    # Scikit-learn referans karşılaştırması
    reference = KMeans(
        n_clusters=INITIAL_K,
        n_init=10,
        random_state=42,
        max_iter=300,
        tol=1e-6
    )

    reference.fit(X_train)

    ari = adjusted_rand_score(
        reference.labels_,
        result["labels"]
    )

    inertia_difference = (
        (
            result["inertia"] -
            reference.inertia_
        ) / reference.inertia_
    ) * 100

    counts = np.bincount(
        result["labels"],
        minlength=INITIAL_K
    )

    kmeans_summary_rows.append({
        "Varlik": asset,
        "Kayit": len(X_train),
        "K": INITIAL_K,
        "Kume_0": counts[0],
        "Kume_1": counts[1],
        "Kume_2": counts[2],
        "Iterasyon": result["iterations"],
        "Bizim_Inertia": result["inertia"],
        "Sklearn_Inertia": reference.inertia_,
        "Inertia_Fark_Yuzde": inertia_difference,
        "ARI": ari,
        "Sure_sn": elapsed
    })

    # Merkezleri orijinal ölçeğe dönüştür
    original_centroids = (
        cluster_scalers[asset]
        .inverse_transform(
            result["centroids"]
        )
    )

    for cluster_id, centroid in enumerate(
        original_centroids
    ):

        row = {
            "asset": asset,
            "cluster": cluster_id,
            "count": counts[cluster_id]
        }

        row.update(
            dict(zip(cluster_columns, centroid))
        )

        centroid_rows.append(row)

    # Temel kontroller
    assert counts.sum() == len(X_train)

    assert len(
        np.unique(result["labels"])
    ) == INITIAL_K

    assert np.isfinite(
        result["centroids"]
    ).all()

    assert result["inertia"] >= 0

# 7. Sonuçları göster
kmeans_summary = pd.DataFrame(
    kmeans_summary_rows
)

kmeans_centroids = pd.DataFrame(
    centroid_rows
)

print("\nK-MEANS ALGORİTMASI SONUÇLARI")

display(kmeans_summary.round(4))

print("\nORİJİNAL ÖLÇEKTE KÜME MERKEZLERİ")

display(kmeans_centroids.round(4))

# 8. Altın için yakınsama grafiği
import matplotlib.pyplot as plt

history = kmeans_results["gold"]["history"]

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, len(history) + 1),
    history,
    marker="o",
    markersize=3
)

plt.title("Altın - K-Means Yakınsama Grafiği")
plt.xlabel("İterasyon")
plt.ylabel("Inertia (SSE)")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    CLUSTER_REPORTS / "kmeans_convergence.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# 9. Sonuçları kaydet
kmeans_summary.to_csv(
    CLUSTER_REPORTS / "kmeans_summary.csv",
    index=False
)

kmeans_centroids.to_csv(
    CLUSTER_REPORTS / "kmeans_centroids.csv",
    index=False
)

print("\nK-Means kontrolleri: BAŞARILI")
print("K-Means algoritması tamamlandı.")

# %% Cell 36

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score
from sklearn.metrics import calinski_harabasz_score
from time import perf_counter

# 1. Denenecek küme sayıları
K_VALUES = range(1, 9)

k_analysis_rows = []
k_candidate_models = {}
optimal_kmeans_results = {}
optimal_k = {}

# 2. Her varlık için farklı K değerlerini dene
for asset, matrices in cluster_matrices.items():

    X_train = matrices["X_train"]
    X_val = matrices["X_validation"]

    k_candidate_models[asset] = {}

    print(f"{asset.upper()} analiz ediliyor...")

    for k in K_VALUES:

        start = perf_counter()

        # Daha önce hesaplanan K=3 sonucunu kullan
        if k == 3:
            result = kmeans_results[asset]
        else:
            result = custom_kmeans(
                X_train,
                k=k,
                n_init=10,
                random_state=42
            )

        labels = result["labels"]

        val_labels = predict_clusters(
            X_val,
            result["centroids"]
        )

        counts = np.bincount(
            labels,
            minlength=k
        )

        train_silhouette = np.nan
        val_silhouette = np.nan
        db_score = np.nan
        ch_score = np.nan

        if 2 <= len(np.unique(labels)) < len(X_train):

            train_silhouette = silhouette_score(
                X_train,
                labels,
                sample_size=min(2000, len(X_train)),
                random_state=42
            )

            db_score = davies_bouldin_score(
                X_train,
                labels
            )

            ch_score = calinski_harabasz_score(
                X_train,
                labels
            )

        if 2 <= len(np.unique(val_labels)) < len(X_val):

            val_silhouette = silhouette_score(
                X_val,
                val_labels
            )

        k_candidate_models[asset][k] = result

        k_analysis_rows.append({
            "asset": asset,
            "k": k,
            "inertia": result["inertia"],
            "train_silhouette": train_silhouette,
            "validation_silhouette": val_silhouette,
            "davies_bouldin": db_score,
            "calinski_harabasz": ch_score,
            "min_cluster_count": counts.min(),
            "min_cluster_pct": (
                counts.min() / len(X_train) * 100
            ),
            "iterations": result["iterations"],
            "evaluation_seconds": (
                perf_counter() - start
            )
        })

# 3. Analiz tablosu
k_analysis = pd.DataFrame(
    k_analysis_rows
)

print("\nKÜME SAYISI ANALİZİ")

display(k_analysis.round(4))

# 4. Elbow noktasını hesapla
def find_elbow(k_values, inertia_values):

    x = np.asarray(k_values, dtype=float)
    y = np.asarray(inertia_values, dtype=float)

    x = (x - x.min()) / (x.max() - x.min())
    y = (y - y.min()) / (y.max() - y.min())

    # İlk ve son nokta arasındaki doğru
    line = 1 - x

    distances = np.abs(y - line)

    return int(
        np.asarray(k_values)[
            np.argmax(distances)
        ]
    )

# 5. En uygun K değerlerini belirle
optimal_k_rows = []

for asset in cluster_matrices:

    asset_results = k_analysis[
        k_analysis["asset"] == asset
    ].sort_values("k")

    elbow_k = find_elbow(
        asset_results["k"].values,
        asset_results["inertia"].values
    )

    candidates = asset_results[
        (asset_results["k"] >= 2) &
        (asset_results["min_cluster_pct"] >= 1) &
        (asset_results["validation_silhouette"].notna())
    ].copy()

    if candidates.empty:
        raise ValueError(
            f"{asset}: Uygun küme adayı bulunamadı."
        )

    best = candidates.sort_values(
        ["validation_silhouette", "k"],
        ascending=[False, True]
    ).iloc[0]

    best_k = int(best["k"])

    optimal_k[asset] = best_k

    optimal_kmeans_results[asset] = (
        k_candidate_models[asset][best_k]
    )

    optimal_k_rows.append({
        "Varlik": asset,
        "Elbow_K": elbow_k,
        "Secilen_K": best_k,
        "Egitim_Silhouette": best["train_silhouette"],
        "Dogrulama_Silhouette": best[
            "validation_silhouette"
        ],
        "Davies_Bouldin": best["davies_bouldin"],
        "Calinski_Harabasz": best["calinski_harabasz"],
        "En_Kucuk_Kume_Yuzde": best["min_cluster_pct"]
    })

optimal_k_summary = pd.DataFrame(
    optimal_k_rows
)

print("\nEN UYGUN KÜME SAYILARI")

display(optimal_k_summary.round(4))

# 6. Elbow grafikleri
fig, axes = plt.subplots(
    2, 3, figsize=(16, 9)
)

for ax, asset in zip(
    axes.ravel(),
    cluster_matrices.keys()
):

    data = k_analysis[
        k_analysis["asset"] == asset
    ]

    elbow_k = optimal_k_summary.loc[
        optimal_k_summary["Varlik"] == asset,
        "Elbow_K"
    ].iloc[0]

    ax.plot(
        data["k"],
        data["inertia"],
        marker="o"
    )

    ax.axvline(
        elbow_k,
        color="red",
        linestyle="--",
        label=f"Elbow K={elbow_k}"
    )

    ax.set_title(asset.upper())
    ax.set_xlabel("Küme sayısı")
    ax.set_ylabel("SSE")
    ax.set_xticks(list(K_VALUES))
    ax.grid(alpha=0.25)
    ax.legend()

fig.suptitle(
    "K-Means - Elbow Analizi",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    CLUSTER_REPORTS / "elbow_analysis.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# 7. Silhouette grafikleri
fig, axes = plt.subplots(
    2, 3, figsize=(16, 9)
)

for ax, asset in zip(
    axes.ravel(),
    cluster_matrices.keys()
):

    data = k_analysis[
        (k_analysis["asset"] == asset) &
        (k_analysis["k"] >= 2)
    ]

    ax.plot(
        data["k"],
        data["train_silhouette"],
        marker="o",
        label="Eğitim"
    )

    ax.plot(
        data["k"],
        data["validation_silhouette"],
        marker="s",
        label="Doğrulama"
    )

    ax.axvline(
        optimal_k[asset],
        color="red",
        linestyle="--",
        label=f"Seçilen K={optimal_k[asset]}"
    )

    ax.set_title(asset.upper())
    ax.set_xlabel("Küme sayısı")
    ax.set_ylabel("Silhouette")
    ax.set_xticks(range(2, 9))
    ax.grid(alpha=0.25)
    ax.legend()

fig.suptitle(
    "K-Means - Silhouette Analizi",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    CLUSTER_REPORTS / "silhouette_analysis.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# 8. Sonuçları kaydet
k_analysis.to_csv(
    CLUSTER_REPORTS / "k_analysis.csv",
    index=False
)

optimal_k_summary.to_csv(
    CLUSTER_REPORTS / "optimal_k_summary.csv",
    index=False
)

# 9. Son kontroller
assert len(optimal_k) == 6
assert len(k_analysis) == 48

assert all(
    2 <= k <= 8
    for k in optimal_k.values()
)

print("\nKüme sayısı kontrolleri: BAŞARILI")

print("\nSeçilen küme sayıları:")

for asset, k in optimal_k.items():
    print(f"{asset}: K={k}")

print("\nElbow ve Silhouette analizi tamamlandı.")

# %% Cell 37

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from time import perf_counter
from scipy.cluster.hierarchy import (
    linkage,
    cut_tree,
    dendrogram
)
from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_score
)

# 1. Minimum kapsayan ağaç - Prim algoritması
def build_mst(X):

    X = np.asarray(X, dtype=float)
    n = len(X)

    visited = np.zeros(n, dtype=bool)
    min_dist = np.full(n, np.inf)
    parent = np.full(n, -1, dtype=int)

    min_dist[0] = 0
    edges = []

    for _ in range(n):

        available = np.where(
            visited,
            np.inf,
            min_dist
        )

        u = int(np.argmin(available))

        visited[u] = True

        if parent[u] != -1:

            edges.append((
                int(parent[u]),
                u,
                float(np.sqrt(min_dist[u]))
            ))

        distances = np.sum(
            (X - X[u]) ** 2,
            axis=1
        )

        update = (
            (~visited) &
            (distances < min_dist)
        )

        min_dist[update] = distances[update]
        parent[update] = u

    return sorted(
        edges,
        key=lambda edge: edge[2]
    )


# 2. Single Linkage algoritmamız
def custom_single_linkage(X):

    n = len(X)

    if n < 2:
        raise ValueError(
            "En az iki kayıt gereklidir."
        )

    edges = build_mst(X)

    parent = np.arange(n)
    sizes = np.ones(n, dtype=int)
    cluster_ids = np.arange(n)

    def find(x):

        while parent[x] != x:

            parent[x] = parent[parent[x]]
            x = parent[x]

        return x

    linkage_rows = []

    for u, v, distance in edges:

        root_u = find(u)
        root_v = find(v)

        if root_u == root_v:
            continue

        id_u = cluster_ids[root_u]
        id_v = cluster_ids[root_v]

        merged_size = (
            sizes[root_u] +
            sizes[root_v]
        )

        linkage_rows.append([
            min(id_u, id_v),
            max(id_u, id_v),
            distance,
            merged_size
        ])

        new_id = n + len(linkage_rows) - 1

        if sizes[root_u] < sizes[root_v]:

            root_u, root_v = root_v, root_u

        parent[root_v] = root_u

        sizes[root_u] = merged_size
        cluster_ids[root_u] = new_id

    return np.asarray(
        linkage_rows,
        dtype=float
    )


# 3. Hiyerarşik ağacı K kümeye ayır
def custom_cut_tree(Z, k):

    n = len(Z) + 1

    if not 1 <= k <= n:
        raise ValueError(
            "Geçersiz küme sayısı."
        )

    groups = {
        i: [i]
        for i in range(n)
    }

    for i in range(n - k):

        left = int(Z[i, 0])
        right = int(Z[i, 1])

        groups[n + i] = (
            groups.pop(left) +
            groups.pop(right)
        )

    labels = np.empty(n, dtype=int)

    for cluster_id, members in enumerate(
        groups.values()
    ):

        labels[members] = cluster_id

    return labels


# 4. Küçük örnek üzerinde doğrulama
X_single_example = np.array([
    [1, 1],
    [1, 2],
    [2, 1],
    [8, 8],
    [8, 9],
    [9, 8]
], dtype=float)

Z_example = custom_single_linkage(
    X_single_example
)

example_single_labels = custom_cut_tree(
    Z_example,
    k=2
)

Z_reference = linkage(
    X_single_example,
    method="single",
    metric="euclidean"
)

reference_example_labels = cut_tree(
    Z_reference,
    n_clusters=2
).ravel()

assert np.allclose(
    Z_example[:, 2],
    Z_reference[:, 2]
)

assert adjusted_rand_score(
    example_single_labels,
    reference_example_labels
) == 1.0

print(
    "Single Linkage algoritma "
    "doğrulaması: BAŞARILI"
)

print("\nÖrnek birleştirme matrisi:")
print(Z_example)


# 5. Altı varlık için Single Linkage
single_linkage_results = {}
single_summary_rows = []
single_profile_rows = []

for asset, matrices in cluster_matrices.items():

    X_train = matrices["X_train"]
    k = optimal_k[asset]

    print(f"\n{asset.upper()} işleniyor...")

    start = perf_counter()

    Z = custom_single_linkage(X_train)

    labels = custom_cut_tree(Z, k)

    elapsed = perf_counter() - start

    # SciPy referans karşılaştırması
    reference_Z = linkage(
        X_train,
        method="single",
        metric="euclidean"
    )

    reference_labels = cut_tree(
        reference_Z,
        n_clusters=k
    ).ravel()

    ari_reference = adjusted_rand_score(
        reference_labels,
        labels
    )

    ari_kmeans = adjusted_rand_score(
        optimal_kmeans_results[asset]["labels"],
        labels
    )

    distance_difference = np.max(
        np.abs(
            Z[:, 2] -
            reference_Z[:, 2]
        )
    )

    counts = np.bincount(
        labels,
        minlength=k
    )

    silhouette = silhouette_score(
        X_train,
        labels
    )

    single_linkage_results[asset] = {
        "linkage": Z,
        "labels": labels,
        "k": k,
        "counts": counts
    }

    single_summary_rows.append({
        "Varlik": asset,
        "Kayit": len(X_train),
        "K": k,
        "Silhouette": silhouette,
        "Scipy_ARI": ari_reference,
        "KMeans_ARI": ari_kmeans,
        "Min_Kume": counts.min(),
        "Max_Kume": counts.max(),
        "Min_Kume_Yuzde": (
            counts.min() /
            len(X_train) * 100
        ),
        "Max_Uzaklik_Farki": distance_difference,
        "Sure_sn": elapsed
    })

    # Orijinal ölçekte küme profilleri
    train_asset = matrices[
        "train_data"
    ].copy()

    train_asset["single_cluster"] = labels

    for cluster_id in range(k):

        members = train_asset[
            train_asset["single_cluster"]
            == cluster_id
        ]

        row = {
            "asset": asset,
            "cluster": cluster_id,
            "count": len(members)
        }

        row.update(
            members[
                cluster_columns
            ].mean().to_dict()
        )

        single_profile_rows.append(row)

    # Matematiksel kontroller
    assert len(Z) == len(X_train) - 1

    assert counts.sum() == len(X_train)

    assert len(np.unique(labels)) == k

    assert np.allclose(
        Z[:, 2],
        reference_Z[:, 2],
        atol=1e-8
    )

    assert np.all(
        np.diff(Z[:, 2]) >= -1e-10
    )

    assert Z[-1, 3] == len(X_train)


# 6. Sonuç tabloları
single_summary = pd.DataFrame(
    single_summary_rows
)

single_profiles = pd.DataFrame(
    single_profile_rows
)

print("\nSINGLE LINKAGE SONUÇLARI")

display(single_summary.round(4))

print("\nSINGLE LINKAGE KÜME PROFİLLERİ")

display(single_profiles.round(4))


# 7. Dendrogram grafikleri
fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)

for ax, asset in zip(
    axes.ravel(),
    single_linkage_results.keys()
):

    result = single_linkage_results[asset]

    Z = result["linkage"]
    k = result["k"]

    threshold = (
        Z[-k, 2] +
        Z[-k + 1, 2]
    ) / 2

    dendrogram(
        Z,
        truncate_mode="lastp",
        p=20,
        leaf_rotation=90,
        leaf_font_size=8,
        show_contracted=True,
        color_threshold=threshold,
        ax=ax
    )

    ax.axhline(
        threshold,
        color="red",
        linestyle="--",
        label=f"K={k}"
    )

    ax.set_title(asset.upper())
    ax.set_xlabel("Kayıt / alt küme")
    ax.set_ylabel("Birleşme uzaklığı")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "Single Linkage - Dendrogram Analizi",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    CLUSTER_REPORTS / "single_linkage_dendrograms.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# 8. Küme büyüklükleri
fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 8)
)

for ax, asset in zip(
    axes.ravel(),
    single_linkage_results.keys()
):

    counts = single_linkage_results[
        asset
    ]["counts"]

    ax.bar(
        range(len(counts)),
        counts
    )

    ax.set_title(asset.upper())
    ax.set_xlabel("Küme")
    ax.set_ylabel("Kayıt sayısı")
    ax.set_xticks(range(len(counts)))
    ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "Single Linkage - Küme Dağılımları",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    CLUSTER_REPORTS / "single_linkage_distribution.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# 9. Raporları kaydet
single_summary.to_csv(
    CLUSTER_REPORTS / "single_linkage_summary.csv",
    index=False
)

single_profiles.to_csv(
    CLUSTER_REPORTS / "single_linkage_profiles.csv",
    index=False
)

assert len(single_linkage_results) == 6

print("\nSingle Linkage kontrolleri: BAŞARILI")
print("Single Linkage algoritması tamamlandı.")

# %% Cell 38

# Single Linkage grafik düzeltmesi
import matplotlib.pyplot as plt
import numpy as np

from scipy.cluster.hierarchy import dendrogram

plt.close("all")

# 1. Dendrogram grafikleri
fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)

for ax, asset in zip(
    axes.ravel(),
    single_linkage_results.keys()
):

    result = single_linkage_results[asset]

    Z = result["linkage"]
    k = result["k"]

    threshold = (
        Z[-k, 2] +
        Z[-k + 1, 2]
    ) / 2

    dendrogram(
        Z,
        truncate_mode="lastp",
        p=20,
        leaf_rotation=90,
        leaf_font_size=8,
        show_contracted=False,
        color_threshold=threshold,
        ax=ax
    )

    ax.axhline(
        threshold,
        color="red",
        linestyle="--",
        label=f"K={k}"
    )

    ax.set_title(asset.upper())
    ax.set_xlabel("Kayıt / alt küme")
    ax.set_ylabel("Birleşme uzaklığı")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "Single Linkage - Dendrogram Analizi",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    CLUSTER_REPORTS / "single_linkage_dendrograms.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 2. Küme dağılım grafikleri
fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 8)
)

for ax, asset in zip(
    axes.ravel(),
    single_linkage_results.keys()
):

    counts = single_linkage_results[
        asset
    ]["counts"]

    bars = ax.bar(
        range(len(counts)),
        counts,
        color="steelblue"
    )

    ax.bar_label(bars, padding=3)

    ax.set_title(asset.upper())
    ax.set_xlabel("Küme")
    ax.set_ylabel("Kayıt sayısı")
    ax.set_xticks(range(len(counts)))
    ax.set_ylim(0, counts.max() * 1.12)
    ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "Single Linkage - Küme Dağılımları",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    CLUSTER_REPORTS / "single_linkage_distribution.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 3. Sonuçları kaydet
single_summary.to_csv(
    CLUSTER_REPORTS / "single_linkage_summary.csv",
    index=False
)

single_profiles.to_csv(
    CLUSTER_REPORTS / "single_linkage_profiles.csv",
    index=False
)


# 4. Son kontroller
assert len(single_linkage_results) == 6

assert np.allclose(
    single_summary["Scipy_ARI"],
    1.0
)

assert np.allclose(
    single_summary["Max_Uzaklik_Farki"],
    0.0,
    atol=1e-8
)

report_files = [
    "single_linkage_dendrograms.png",
    "single_linkage_distribution.png",
    "single_linkage_summary.csv",
    "single_linkage_profiles.csv"
]

for filename in report_files:
    assert (CLUSTER_REPORTS / filename).exists()

print("\nGrafik oluşturma: BAŞARILI")
print("Rapor kaydetme: BAŞARILI")
print("Single Linkage kontrolleri: BAŞARILI")

print("\nRapor klasörü:", CLUSTER_REPORTS)

print("\nSINGLE LINKAGE ALGORİTMASI TAMAMLANDI.")

# %% Cell 39

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist

# 1. Algoritma karşılaştırması

comparison_rows = []
regime_rows = []
regime_history_rows = []

for asset, matrices in cluster_matrices.items():

    X_train = matrices["X_train"]
    X_validation = matrices["X_validation"]

    k = optimal_k[asset]

    km_labels = np.asarray(
        optimal_kmeans_results[asset]["labels"]
    )

    sl_labels = np.asarray(
        single_linkage_results[asset]["labels"]
    )

    for method, labels in [
        ("K-Means", km_labels),
        ("Single Linkage", sl_labels)
    ]:

        counts = np.bincount(labels, minlength=k)

        comparison_rows.append({
            "asset": asset,
            "algorithm": method,
            "k": k,
            "silhouette": silhouette_score(
                X_train, labels
            ),
            "min_cluster": counts.min(),
            "max_cluster": counts.max(),
            "min_cluster_pct": (
                counts.min() / len(labels) * 100
            ),
            "max_cluster_pct": (
                counts.max() / len(labels) * 100
            ),
            "singleton_clusters": (
                counts == 1
            ).sum()
        })

    # 2. K-Means küme merkezleri

    centers = np.vstack([
        X_train[km_labels == c].mean(axis=0)
        for c in range(k)
    ])

    train_data = matrices["train_data"].copy()
    validation_data = matrices["validation_data"].copy()

    assert len(train_data) == len(km_labels)
    assert len(validation_data) == len(X_validation)

    train_data["cluster"] = km_labels

    validation_data["cluster"] = np.argmin(
        cdist(X_validation, centers),
        axis=1
    )

    # 3. Eğitim verisine göre rejimleri isimlendir

    momentum_order = (
        train_data.groupby("cluster")["return_20"]
        .mean()
        .sort_values()
        .index.tolist()
    )

    if k == 2:
        regime_names = [
            "Gorece_Zayif_Trend",
            "Gorece_Guclu_Trend"
        ]
    else:
        regime_names = [
            "Gorece_Zayif_Trend",
            "Orta_Trend",
            "Gorece_Guclu_Trend"
        ]

    regime_map = dict(
        zip(momentum_order, regime_names)
    )

    # 4. Piyasa rejimlerinin analizi

    for split_name, frame in [
        ("train", train_data),
        ("validation", validation_data)
    ]:

        frame["regime"] = frame["cluster"].map(
            regime_map
        )

        for cluster_id, members in frame.groupby(
            "cluster"
        ):

            row = {
                "asset": asset,
                "split": split_name,
                "cluster": cluster_id,
                "regime": regime_map[cluster_id],
                "count": len(members),
                "cluster_pct": (
                    len(members) / len(frame) * 100
                ),
                "mean_return_1": members[
                    "return_1"
                ].mean(),
                "mean_return_5": members[
                    "return_5"
                ].mean(),
                "mean_return_20": members[
                    "return_20"
                ].mean(),
                "mean_rsi": members[
                    "rsi_14"
                ].mean(),
                "mean_volatility": members[
                    "volatility_20"
                ].mean()
            }

            # Sonraki gözlemin gerçek sonucu

            valid_direction = members[
                "target_direction_1"
            ].dropna()

            row["future_valid_count"] = len(
                valid_direction
            )

            row["next_up_pct"] = (
                (valid_direction == 1).mean() * 100
            )

            row["next_down_pct"] = (
                (valid_direction == -1).mean() * 100
            )

            row["next_flat_pct"] = (
                (valid_direction == 0).mean() * 100
            )

            row["next_mean_return"] = members[
                "target_return_1"
            ].mean()

            baseline = frame[
                "target_direction_1"
            ].dropna()

            row["baseline_up_pct"] = (
                (baseline == 1).mean() * 100
            )

            row["up_gain_pp"] = (
                row["next_up_pct"]
                - row["baseline_up_pct"]
            )

            regime_rows.append(row)

        history = frame[[
            "date",
            "asset",
            "cluster",
            "regime",
            "value"
        ]].copy()

        history["split"] = split_name

        regime_history_rows.append(history)


# 5. Sonuç tabloları

cluster_comparison = pd.DataFrame(
    comparison_rows
)

market_regimes = pd.DataFrame(
    regime_rows
)

regime_history = pd.concat(
    regime_history_rows,
    ignore_index=True
)

print("K-MEANS VE SINGLE LINKAGE KARŞILAŞTIRMASI")

display(
    cluster_comparison.round(4)
)

print("\nEĞİTİM DÖNEMİ PİYASA REJİMLERİ")

display(
    market_regimes[
        market_regimes["split"] == "train"
    ].round(4)
)

print("\nDOĞRULAMA DÖNEMİ PİYASA REJİMLERİ")

display(
    market_regimes[
        market_regimes["split"] == "validation"
    ].round(4)
)


# 6. Algoritma karşılaştırma grafikleri

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 5)
)

cluster_comparison.pivot(
    index="asset",
    columns="algorithm",
    values="silhouette"
).plot(
    kind="bar",
    ax=axes[0],
    rot=0
)

axes[0].set_title(
    "Algoritmalar - Silhouette Karşılaştırması"
)

axes[0].set_ylabel("Silhouette")
axes[0].grid(axis="y", alpha=0.25)

cluster_comparison.pivot(
    index="asset",
    columns="algorithm",
    values="max_cluster_pct"
).plot(
    kind="bar",
    ax=axes[1],
    rot=0
)

axes[1].set_title(
    "En Büyük Kümenin Veri İçindeki Payı"
)

axes[1].set_ylabel("Kayıt oranı (%)")
axes[1].grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    CLUSTER_REPORTS / "algorithm_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 7. Piyasa rejimlerinde yükseliş oranları

fig, axes = plt.subplots(
    2, 3,
    figsize=(17, 10)
)

for ax, asset in zip(
    axes.ravel(),
    sorted(market_regimes["asset"].unique())
):

    subset = market_regimes[
        market_regimes["asset"] == asset
    ]

    subset.pivot(
        index="regime",
        columns="split",
        values="next_up_pct"
    ).plot(
        kind="bar",
        ax=ax,
        rot=15
    )

    ax.axhline(
        50,
        color="gray",
        linestyle="--"
    )

    ax.set_title(asset.upper())
    ax.set_ylabel("Sonraki yükseliş oranı (%)")
    ax.set_xlabel("Piyasa rejimi")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "Piyasa Rejimleri - Sonraki Fiyat Hareketleri",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    CLUSTER_REPORTS / "market_regime_direction.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 8. Tarihsel piyasa rejimleri

fig, axes = plt.subplots(
    3, 2,
    figsize=(17, 13)
)

regime_colors = {
    "Gorece_Zayif_Trend": "#dc2626",
    "Orta_Trend": "#eab308",
    "Gorece_Guclu_Trend": "#16a34a"
}

for ax, asset in zip(
    axes.ravel(),
    sorted(regime_history["asset"].unique())
):

    subset = regime_history[
        regime_history["asset"] == asset
    ].sort_values("date")

    ax.plot(
        subset["date"],
        subset["value"],
        color="gray",
        alpha=0.35,
        linewidth=0.7
    )

    for regime, members in subset.groupby(
        "regime"
    ):

        ax.scatter(
            members["date"],
            members["value"],
            color=regime_colors[regime],
            s=5,
            alpha=0.7,
            label=regime
        )

    validation_start = subset.loc[
        subset["split"] == "validation",
        "date"
    ].min()

    ax.axvline(
        validation_start,
        color="black",
        linestyle="--",
        label="Dogrulama baslangici"
    )

    ax.set_title(asset.upper())
    ax.set_ylabel("Fiyat")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)

fig.suptitle(
    "K-Means - Tarihsel Piyasa Rejimleri",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    CLUSTER_REPORTS / "historical_market_regimes.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 9. Raporları kaydet

cluster_comparison.to_csv(
    CLUSTER_REPORTS / "algorithm_comparison.csv",
    index=False
)

market_regimes.to_csv(
    CLUSTER_REPORTS / "market_regimes.csv",
    index=False
)

regime_history.to_csv(
    CLUSTER_REPORTS / "market_regime_history.csv",
    index=False
)


# 10. Son kontroller

assert len(cluster_comparison) == 12

assert market_regimes["asset"].nunique() == 6

assert set(regime_history["split"]) == {
    "train", "validation"
}

assert not regime_history["regime"].isna().any()

assert not regime_history.duplicated(
    ["asset", "date"]
).any()

assert len(regime_history) == sum(
    len(m["X_train"]) + len(m["X_validation"])
    for m in cluster_matrices.values()
)

print("\nKÜMELEME AŞAMASI GENEL ÖZETİ")

print("Analiz edilen varlık:", 6)

print("Uygulanan algoritma:", 2)

print("K-Means küme sayısı:", sum(optimal_k.values()))

print("Single Linkage küme sayısı:", sum(optimal_k.values()))

print("Piyasa rejimi kayıtları:", len(regime_history))

print("Kullanılan bölümler: Eğitim ve doğrulama")

print("Test verisi: Kullanılmadı")

print("Rapor klasörü:", CLUSTER_REPORTS)

print("\nSon kontroller: BAŞARILI")

print("KÜMELEME AŞAMASI TAMAMLANDI.")
