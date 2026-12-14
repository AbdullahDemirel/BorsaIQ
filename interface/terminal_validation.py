# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 91
# ==========================================================
# BORSAIQ — HÜCRE 10
# NİHAİ SİSTEM TESTLERİ
# ==========================================================

import pandas as pd
import numpy as np
import json
import time

from pathlib import Path

start10 = time.perf_counter()

ROOT10 = Path("/content/drive/MyDrive/BorsaIQ")
REPORTS10 = ROOT10 / "reports"

results10 = []
warnings10 = []

def check10(name, condition, detail=""):
    passed = bool(condition)

    results10.append({
        "test": name,
        "passed": passed,
        "detail": str(detail)
    })

    status = "BAŞARILI" if passed else "BAŞARISIZ"

    print(f"[{status}] {name}")

    if detail:
        print(f"    {detail}")

def warn10(message):
    warnings10.append(message)
    print(f"[UYARI] {message}")

def section10(name):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

assets10 = {
    "gold", "silver", "brent",
    "wti", "usd_try", "eur_try"
}

payload10 = biq_build_payload()
reports10 = payload10["premium91"]["reports"]

def table10(name):
    table = reports10[name]

    return pd.DataFrame(
        table["rows"],
        columns=table["columns"]
    )

# ==========================================================
# 1. VERİ BÜTÜNLÜĞÜ
# ==========================================================

section10("1. VERİ BÜTÜNLÜĞÜ")

prices10 = BIQ_PRICE_DATA.copy()

check10(
    "Toplam fiyat kaydı",
    len(prices10) == 35667,
    len(prices10)
)

check10(
    "Altı finansal varlık",
    set(prices10["asset"]) == assets10
)

check10(
    "Tekrarlanan fiyat kaydı yok",
    not prices10.duplicated(
        ["asset", "date"]
    ).any()
)

check10(
    "Eksik kapanış fiyatı yok",
    prices10["close"].notna().all()
)

check10(
    "Kapanış fiyatları sonlu",
    np.isfinite(prices10["close"]).all()
)

dates10 = pd.to_datetime(prices10["date"])

check10(
    "Son veri tarihi",
    dates10.max() == pd.Timestamp("2026-12-11"),
    dates10.max()
)

# ==========================================================
# 2. FİNANS GRAFİKLERİ
# ==========================================================

section10("2. FİNANS GRAFİKLERİ")

ohlc10 = prices10.dropna(
    subset=["open", "high", "low", "close"]
)

check10(
    "OHLC üst sınırları",
    (
        ohlc10["high"] >=
        ohlc10[["open", "close"]].max(axis=1)
    ).all()
)

check10(
    "OHLC alt sınırları",
    (
        ohlc10["low"] <=
        ohlc10[["open", "close"]].min(axis=1)
    ).all()
)

check10(
    "Negatif hacim bulunmuyor",
    prices10["volume"].dropna().ge(0).all()
)

fx10 = prices10[
    prices10["asset"].isin(["usd_try", "eur_try"])
]

check10(
    "Döviz için sahte OHLCV üretilmemiş",
    fx10[
        ["open", "high", "low", "volume"]
    ].isna().all().all()
)

check10(
    "WTI negatif tarihsel fiyatı korunmuş",
    prices10.loc[
        prices10["asset"] == "wti", "close"
    ].lt(0).any()
)

for asset in sorted(assets10):

    tech10 = biq_technical_indicators(
        biq_get_price_data(asset)
    )

    check10(
        f"{asset}: RSI sınırları",
        tech10["rsi"].dropna().between(0, 100).all()
    )

    bb10 = tech10.dropna(
        subset=["bb_upper", "bb_lower"]
    )

    check10(
        f"{asset}: Bollinger bantları",
        (bb10["bb_upper"] >= bb10["bb_lower"]).all()
    )

# ==========================================================
# 3. EKONOMİK VE JEOPOLİTİK ANALİZ
# ==========================================================

section10("3. EKONOMİK VE JEOPOLİTİK ANALİZ")

for name in [
    "economic_correlation",
    "gpr_correlation_daily",
    "gpr_correlation_monthly"
]:

    df10 = table10(name)

    check10(
        f"{name}: kayıt mevcut",
        not df10.empty,
        len(df10)
    )

    for metric in ["Pearson", "Spearman"]:

        values10 = pd.to_numeric(
            df10[metric], errors="coerce"
        ).dropna()

        check10(
            f"{name}: {metric} sınırları",
            len(values10) > 0 and
            values10.between(-1, 1).all()
        )

for name in [
    "fed_regime_analysis",
    "gpr_risk_daily"
]:

    df10 = table10(name)

    check10(
        f"{name}: 24 kayıt",
        len(df10) == 24
    )

    check10(
        f"{name}: yükseliş oranı",
        df10["up_rate"].between(0, 1).all()
    )

    check10(
        f"{name}: volatilite",
        df10["volatility"].ge(0).all()
    )

    source_name10 = (
        "fed_regime_analysis.csv"
        if name == "fed_regime_analysis"
        else "gpr_risk_analysis.csv"
    )

    source10 = pd.read_csv(
        REPORTS10 / "eda" / source_name10
    )

    for raw_col, ui_col in [
        ("Ortalama_Getiri", "mean_return"),
        ("Volatilite", "volatility"),
        ("Yukselis_Orani", "up_rate")
    ]:

        check10(
            f"{name}: {ui_col} kaynak uyumu",
            np.allclose(
                source10[raw_col].to_numpy() / 100,
                df10[ui_col].to_numpy(),
                equal_nan=True
            )
        )

# ==========================================================
# 4. APRIORI ANALİZİ
# ==========================================================

section10("4. APRIORI ANALİZİ")

rules10 = table10("all_rules")
strong10 = table10("strong_rules")
validated10 = table10("validated_rules")

check10(
    "Tüm Apriori kuralları",
    len(rules10) == 10151,
    len(rules10)
)

check10(
    "Güçlü kurallar",
    len(strong10) == 695,
    len(strong10)
)

check10(
    "Doğrulanmış kurallar",
    len(validated10) == 153,
    len(validated10)
)

check10(
    "Support sınırları",
    rules10["support"].between(0, 1).all()
)

check10(
    "Confidence sınırları",
    rules10["confidence"].between(0, 1).all()
)

check10(
    "Lift değerleri geçerli",
    np.isfinite(rules10["lift"]).all()
    and rules10["lift"].gt(0).all()
)

# ==========================================================
# 5. KÜMELEME ANALİZİ
# ==========================================================

section10("5. KÜMELEME ANALİZİ")

comparison10 = table10("algorithm_comparison")
k10 = table10("k_analysis")
sizes10 = table10("cluster_sizes")
centers10 = table10("cluster_centers")
profiles10 = table10("cluster_profiles")

check10(
    "Algoritma karşılaştırmaları",
    len(comparison10) == 12
)

check10(
    "K-Means ve Single Linkage mevcut",
    comparison10["algorithm"].nunique() == 2
)

check10(
    "K analizi kayıtları",
    len(k10) == 42
)

check10(
    "K değerleri 2-8 arasında",
    set(k10["k"]) == set(range(2, 9))
)

check10(
    "Eğitim Silhouette sınırları",
    k10["train_silhouette"].between(-1, 1).all()
)

check10(
    "Doğrulama Silhouette sınırları",
    k10["validation_silhouette"]
    .dropna().between(-1, 1).all()
)

check10(
    "Küme büyüklükleri pozitif",
    sizes10["count"].gt(0).all()
)

check10(
    "Sekiz profil özelliği",
    profiles10["feature"].nunique() == 8
)

check10(
    "Küme merkezi kayıtları",
    len(centers10) == 144
)

check10(
    "Küme profil kayıtları",
    len(profiles10) == 256
)

# Farklı deneylerin K değerlerini karşılaştır.

for _, row in comparison10.iterrows():

    matching10 = sizes10[
        (sizes10["asset"] == row["asset"]) &
        (sizes10["algorithm"] == row["algorithm"])
    ]

    available_k10 = set(matching10["k"])

    if row["k"] not in available_k10:

        warn10(
            f"{row['asset']} / {row['algorithm']}: "
            f"Karşılaştırma K={row['k']}, "
            f"profil K={sorted(available_k10)}. "
            "Deney kapsamları doğrulanmalı."
        )

# ==========================================================
# 6. MODEL LABORATUVARI
# ==========================================================

section10("6. MODEL LABORATUVARI")

validation10 = table10("model_validation")
final10 = table10("model_final_test")

check10(
    "48 model doğrulama sonucu",
    len(validation10) == 48
)

check10(
    "Sekiz sınıflandırma algoritması",
    validation10["algorithm"].nunique() == 8
)

check10(
    "Varlık-algoritma çiftleri benzersiz",
    not validation10.duplicated(
        ["asset", "algorithm"]
    ).any()
)

check10(
    "Altı nihai model",
    len(final10) == 6
    and set(final10["asset"]) == assets10
)

check10(
    "Toplam nihai test gözlemi",
    final10["test_size"].sum() == 5347,
    final10["test_size"].sum()
)

metrics10 = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1"
]

for metric in metrics10:

    check10(
        f"Doğrulama {metric} sınırları",
        validation10[metric].between(0, 1).all()
    )

    check10(
        f"Nihai test {metric} sınırları",
        final10[metric].between(0, 1).all()
    )

for _, row in final10.iterrows():

    model10 = BIQ_MODEL_RESULTS[row["asset"]]

    check10(
        f"{row['asset']}: model ve metrik uyumu",
        model10["model_name"] == row["model_name"]
        and all(
            np.isclose(model10[m], row[m])
            for m in metrics10
        )
    )

# ==========================================================
# 7. YAPAY ZEKÂ TAHMİNLERİ
# ==========================================================

section10("7. YAPAY ZEKÂ TAHMİNLERİ")

check10(
    "Altı varlık için tahmin",
    set(BIQ_PREDICTIONS) == assets10
)

probability_count10 = 0

for asset, prediction in BIQ_PREDICTIONS.items():

    check10(
        f"{asset}: tahmin sınıfı",
        prediction["label"] in [
            "Yükseliş", "Düşüş", "Yatay"
        ]
    )

    check10(
        f"{asset}: tahmin tarihi",
        str(prediction["as_of"])[:10] == "2026-12-11"
    )

    probs10 = [
        prediction.get("probability_down"),
        prediction.get("probability_flat"),
        prediction.get("probability_up")
    ]

    if prediction.get("probability_available"):

        probability_count10 += 1

        check10(
            f"{asset}: olasılık toplamı ve sınırları",
            all(
                p is not None and
                np.isfinite(p) and 0 <= p <= 1
                for p in probs10
            )
            and np.isclose(sum(probs10), 1)
        )

    else:

        check10(
            f"{asset}: sahte olasılık yok",
            all(p is None for p in probs10)
        )

check10(
    "Olasılık destekleyen model sayısı",
    probability_count10 == 4
)

# ==========================================================
# 8. ARAYÜZ VE JSON BÜTÜNLÜĞÜ
# ==========================================================

section10("8. ARAYÜZ VE JSON BÜTÜNLÜĞÜ")

required10 = {
    "economic_correlation",
    "fed_regime_analysis",
    "gpr_correlation_daily",
    "gpr_correlation_monthly",
    "gpr_risk_daily",
    "all_rules",
    "apriori_summary",
    "best_asset_rules",
    "category_thresholds",
    "frequent_itemsets",
    "rule_validation",
    "strong_rules",
    "validated_rules",
    "algorithm_comparison",
    "k_analysis",
    "cluster_sizes",
    "cluster_profiles",
    "cluster_centers",
    "model_validation",
    "model_final_test",
    "model_baseline"
}

check10(
    "Gerekli 21 rapor bağlantısı",
    required10.issubset(reports10),
    f"Bağlı rapor: {len(reports10)}"
)

check10(
    "Altı varlık arayüzde mevcut",
    set(payload10["assets"]) == assets10
)

check10(
    "Nihai model metrikleri onaylı",
    payload10["premium91"]["final_metrics_confirmed"]
)

try:

    serialized10 = json.dumps(
        payload10,
        ensure_ascii=False,
        allow_nan=False
    )

    check10("JSON serileştirme", True)

except Exception as exc:

    check10("JSON serileştirme", False, exc)

check10(
    "HTML veri yer tutucusu",
    BIQ_HTML.count("__BIQ_DATA__") == 1
)

check10(
    "HTML CSS yer tutucusu",
    BIQ_HTML.count("__BIQ_CSS__") == 1
)

for warning in payload10["premium91"]["warnings"]:
    warn10(str(warning))

# ==========================================================
# 9. NİHAİ TEST RAPORU
# ==========================================================

section10("BORSAIQ — NİHAİ TEST RAPORU")

results_df10 = pd.DataFrame(results10)

total10 = len(results_df10)
passed10 = int(results_df10["passed"].sum())
failed10 = total10 - passed10

elapsed10 = time.perf_counter() - start10

print(f"Toplam test       : {total10}")
print(f"Başarılı test     : {passed10}")
print(f"Başarısız test    : {failed10}")
print(f"Bilimsel uyarı    : {len(warnings10)}")
print(f"Başarı oranı      : %{100 * passed10 / total10:.2f}")
print(f"Çalışma süresi    : {elapsed10:.2f} saniye")

if failed10:

    print("\nBAŞARISIZ TESTLER:")

    print(
        results_df10[
            ~results_df10["passed"]
        ].to_string(index=False)
    )

if warnings10:

    print("\nİNCELENECEK UYARILAR:")

    for warning in warnings10:
        print("-", warning)

print("\nYeni model eğitimi: Hayır")
print("Yeni veri indirme: Hayır")
print("Kaynak dosya değişikliği: Hayır")
print("Arayüz değişikliği: Hayır")

if failed10 == 0 and not warnings10:
    print("\nSONUÇ: OTOMATİK KONTROLLER BAŞARILI")

elif failed10 == 0:
    print("\nSONUÇ: BAŞARILI — UYARILAR İNCELENMELİ")

else:
    print("\nSONUÇ: DÜZELTME GEREKLİ")

print("=" * 70)

# %% Cell 92
# BORSAIQ - Son bilimsel doğrulama

from pathlib import Path
import pandas as pd

root = Path("/content/drive/MyDrive/BorsaIQ/reports")

names = [
    "algorithm_comparison.csv",
    "optimal_k_summary.csv",
    "kmeans_summary.csv",
    "single_linkage_summary.csv",
    "clustering_data_summary.csv",
    "kmeans_centroids.csv",
    "single_linkage_profiles.csv"
]

for name in names:
    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    paths = list(root.rglob(name))

    if not paths:
        print("Rapor bulunamadı.")
        continue

    for path in paths:
        df = pd.read_csv(path)

        print("Dosya:", path)
        print("Boyut:", df.shape)
        print("Sütunlar:", df.columns.tolist())
        print(df.head(12).to_string(index=False))

print("\nKontrol tamamlandı.")
print("Yeni model eğitimi: Hayır")
print("Dosya değişikliği: Hayır")
