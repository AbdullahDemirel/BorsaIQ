# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 84
from pathlib import Path
import pandas as pd

BIQ_ROOT = Path("/content/drive/MyDrive/BorsaIQ")
BIQ_REPORTS = BIQ_ROOT / "reports"

required_reports = {
    "EKONOMİK ANALİZ": [
        "economic_correlation.csv",
        "fed_regime_analysis.csv"
    ],
    "JEOPOLİTİK RİSK": [
        "gpr_correlation.csv",
        "gpr_risk_analysis.csv"
    ],
    "APRIORI": [
        "all_rules.csv",
        "apriori_summary.csv",
        "best_asset_rules.csv",
        "category_thresholds.csv",
        "frequent_itemsets.csv",
        "rule_validation.csv",
        "strong_rules.csv",
        "validated_rules.csv"
    ],
    "KÜMELEME": [
        "algorithm_comparison.csv",
        "clustering_data_summary.csv",
        "k_analysis.csv",
        "kmeans_centroids.csv",
        "kmeans_summary.csv",
        "market_regimes.csv",
        "optimal_k_summary.csv",
        "single_linkage_profiles.csv",
        "single_linkage_summary.csv"
    ],
    "MODEL LABORATUVARI": [
        "all_model_results.csv",
        "algorithm_summary.csv",
        "extended_baselines.csv",
        "best_vs_strongest_baseline.csv",
        "final_test_results.csv",
        "final_test_baselines.csv",
        "final_test_data_periods.csv"
    ]
}

assert BIQ_REPORTS.is_dir(), "Rapor klasörü bulunamadı."

found = 0
missing = 0
errors = 0

print("=" * 80)
print("BORSAIQ — HÜCRE 9.2.1 RAPOR ŞEMA KONTROLÜ")
print("=" * 80)

for category, filenames in required_reports.items():

    print("\n" + "=" * 80)
    print(category)
    print("=" * 80)

    for filename in filenames:

        matches = sorted(BIQ_REPORTS.rglob(filename))

        if not matches:
            print(f"\nBULUNAMADI: {filename}")
            missing += 1
            continue

        for path in matches:
            try:
                df = pd.read_csv(path)
                found += 1

                print(f"\nRapor: {filename}")
                print(f"Konum: {path.relative_to(BIQ_ROOT)}")
                print(f"Boyut: {df.shape}")
                print(f"Sütunlar: {df.columns.tolist()}")

                print("Örnek kayıtlar:")
                print(df.head(2).to_json(
                    orient="records",
                    force_ascii=False,
                    indent=2
                ))

            except Exception as e:
                errors += 1
                print(f"OKUMA HATASI: {path.name}: {e}")

print("\n" + "=" * 80)
print("MEVCUT ARAYÜZ DEĞİŞKENLERİ")
print("=" * 80)

for name in [
    "BIQ_HTML",
    "BIQ_CSS",
    "BIQ_REPORTS_91",
    "BIQ91_FINAL_METRICS_CONFIRMED",
    "BIQ_MODEL_RESULTS",
    "BIQ_PREDICTIONS",
    "biq_build_payload",
    "biq91_restore"
]:
    print(f"{name}: {'Hazır' if name in globals() else 'Eksik'}")

if "BIQ_MODEL_RESULTS" in globals():
    print("\nNihai model sonuçları:")
    print(BIQ_MODEL_RESULTS)

if "BIQ_REPORTS_91" in globals():
    print("\nYeni arayüzde bağlı raporlar:")
    print(list(BIQ_REPORTS_91.keys()))

print("\n" + "=" * 80)
print("KONTROL ÖZETİ")
print("=" * 80)

print(f"Okunan rapor: {found}")
print(f"Bulunamayan rapor: {missing}")
print(f"Okuma hatası: {errors}")
print("Yeni model eğitimi: Hayır")
print("Dosya değişikliği: Hayır")
print("Arayüz değişikliği: Hayır")
print("Şema kontrolü tamamlandı.")

# %% Cell 85
# BORSAIQ — HÜCRE 9.2.2
# GERÇEK VERİ BAĞLANTILARI

from pathlib import Path
import pandas as pd
import numpy as np
import json

ROOT = Path("/content/drive/MyDrive/BorsaIQ/reports")

def load_report(path):
    df = pd.read_csv(ROOT / path)
    assert not df.empty, f"Boş rapor: {path}"
    return df

reports92 = {}

# ==================================================
# 1. EKONOMİK ANALİZ
# ==================================================

reports92["economic_correlation"] = load_report(
    "eda/economic_correlation.csv"
)

regime_columns = {
    "Kayit": "count",
    "Ortalama_Getiri": "mean_return",
    "Medyan_Getiri": "median_return",
    "Volatilite": "volatility",
    "Yukselis_Orani": "up_rate",
    "Dusus_Orani": "down_rate"
}

reports92["fed_regime_analysis"] = load_report(
    "eda/fed_regime_analysis.csv"
).rename(columns=regime_columns)

# ==================================================
# 2. JEOPOLİTİK RİSK
# ==================================================

gpr = load_report("eda/gpr_correlation.csv")

daily_names = {
    "Günlük Küresel Risk",
    "Jeopolitik Olaylar",
    "Jeopolitik Tehditler"
}

daily_mask = gpr["Gösterge"].isin(daily_names)

monthly_mask = gpr["Gösterge"].str.contains(
    "Aylık|Türkiye",
    case=False,
    na=False
)

reports92["gpr_correlation_daily"] = (
    gpr.loc[daily_mask].copy()
)

reports92["gpr_correlation_monthly"] = (
    gpr.loc[monthly_mask].copy()
)

unknown = gpr.loc[
    ~(daily_mask | monthly_mask), "Gösterge"
].unique()

if len(unknown):
    print("Frekansı ayrıca kontrol edilecek:", unknown)

reports92["gpr_risk_daily"] = load_report(
    "eda/gpr_risk_analysis.csv"
).rename(columns=regime_columns)

# ==================================================
# 3. APRIORI ANALİZİ
# ==================================================

apriori_names = [
    "all_rules",
    "apriori_summary",
    "best_asset_rules",
    "category_thresholds",
    "frequent_itemsets",
    "rule_validation",
    "strong_rules",
    "validated_rules"
]

for name in apriori_names:
    reports92[name] = load_report(
        f"apriori/{name}.csv"
    )

# ==================================================
# 4. KÜMELEME ANALİZİ
# ==================================================

comparison = load_report(
    "clustering/algorithm_comparison.csv"
)

reports92["algorithm_comparison"] = comparison

k_analysis = load_report(
    "clustering/k_analysis.csv"
)

reports92["k_analysis"] = k_analysis

centers = load_report(
    "clustering/kmeans_centroids.csv"
)

centers["algorithm"] = "K-Means"

single_profiles = load_report(
    "clustering/single_linkage_profiles.csv"
)

single_profiles["algorithm"] = "Single Linkage"

reports92["cluster_centers"] = centers

reports92["cluster_profiles"] = pd.concat(
    [centers, single_profiles],
    ignore_index=True
)

reports92["cluster_sizes"] = comparison.copy()

# ==================================================
# 5. MODEL LABORATUVARI
# ==================================================

validation = load_report(
    "model_comparison/all_model_results.csv"
)

validation = validation.rename(columns={
    "validation_accuracy": "accuracy",
    "validation_balanced_accuracy": "balanced_accuracy",
    "validation_macro_f1": "macro_f1"
})

validation["split"] = "validation"

assert len(validation) == 48
assert validation["algorithm"].nunique() == 8
assert validation["asset"].nunique() == 6

reports92["model_validation"] = validation

# ==================================================
# 6. NİHAİ TEST SONUÇLARI
# ==================================================

final_test = load_report(
    "final_test/final_test_results.csv"
)

final_test = final_test.rename(columns={
    "test_accuracy": "accuracy",
    "test_balanced_accuracy": "balanced_accuracy",
    "test_macro_f1": "macro_f1",
    "test_samples": "test_size"
})

final_test["split"] = "test"
final_test["model_name"] = final_test["algorithm"]

assert len(final_test) == 6
assert final_test["asset"].is_unique
assert final_test["test_size"].sum() == 5347

for _, row in final_test.iterrows():
    existing = BIQ_MODEL_RESULTS[row["asset"]]

    assert existing["model_name"] == row["algorithm"]

    for metric in [
        "accuracy",
        "balanced_accuracy",
        "macro_f1"
    ]:
        assert np.isclose(
            existing[metric],
            row[metric]
        )

reports92["model_final_test"] = final_test

# ==================================================
# 7. BASELINE SONUÇLARI
# ==================================================

baseline_val = load_report(
    "model_comparison/extended_baselines.csv"
)

baseline_val["split"] = "validation"

baseline_test = load_report(
    "final_test/final_test_baselines.csv"
)

baseline_test["split"] = "test"

baseline = pd.concat(
    [baseline_val, baseline_test],
    ignore_index=True
)

baseline["algorithm"] = baseline["baseline"]

reports92["model_baseline"] = baseline

# ==================================================
# 8. GÜVENLİ ENTEGRASYON
# ==================================================

if "BIQ_REPORTS_BACKUP_92" not in globals():
    BIQ_REPORTS_BACKUP_92 = BIQ_REPORTS_91.copy()

old_reports = BIQ_REPORTS_91.copy()
old_confirmation = BIQ91_FINAL_METRICS_CONFIRMED

try:
    BIQ_REPORTS_91.update(reports92)
    BIQ91_FINAL_METRICS_CONFIRMED = True

    payload92 = biq_build_payload()

    json.dumps(
        payload92,
        ensure_ascii=False,
        allow_nan=False
    )

    connected = payload92["premium91"]["reports"]

    assert len(
        connected["model_validation"]["rows"]
    ) == 48

    assert len(
        connected["model_final_test"]["rows"]
    ) == 6

    assert len(
        connected["all_rules"]["rows"]
    ) == 10151

    assert len(
        connected["validated_rules"]["rows"]
    ) == 153

except Exception:
    BIQ_REPORTS_91.clear()
    BIQ_REPORTS_91.update(old_reports)
    BIQ91_FINAL_METRICS_CONFIRMED = old_confirmation
    raise

# ==================================================
# 9. SONUÇ RAPORU
# ==================================================

print("=" * 65)
print("BORSAIQ — HÜCRE 9.2.2")
print("=" * 65)

for name, table in connected.items():
    print(f"{name:32} : {len(table['rows']):>6} kayıt")

print("-" * 65)

print("Bağlanan rapor:", len(connected))
print("Model doğrulama kaydı: 48/48")
print("Nihai test modeli: 6/6")
print("Nihai test gözlemi: 5347")
print("Nihai metrik doğrulaması: Başarılı")
print("JSON kontrolü: Başarılı")
print("Rapor uyarıları:", payload92["premium91"]["warnings"])
print("Yeni model eğitimi: Hayır")
print("HTML/CSS değişikliği: Hayır")
print("Kaynak CSV değişikliği: Hayır")

print("=" * 65)

biq_launch_terminal()

# %% Cell 87
# BORSAIQ — HÜCRE 9.3
# SON VERİ BAĞLANTISI DÜZELTMELERİ

from pathlib import Path
import pandas as pd
import numpy as np
import json

ROOT = Path("/content/drive/MyDrive/BorsaIQ/reports")

fix93 = {}

# ==================================================
# 1. FED VE GPR YÜZDE DÜZELTMELERİ
# ==================================================

def prepare_regime(path):
    df = pd.read_csv(ROOT / path)

    df = df.rename(columns={
        "fed_regime": "regime",
        "Kayit": "count",
        "Ortalama_Getiri": "mean_return",
        "Medyan_Getiri": "median_return",
        "Volatilite": "volatility",
        "Yukselis_Orani": "up_rate",
        "Dusus_Orani": "down_rate"
    })

    # Kaynak değerler yüzde birimindedir.
    # Arayüz tekrar 100 ile çarptığı için
    # yalnızca arayüz kopyasında oranlara dönüştür.

    for col in [
        "mean_return",
        "median_return",
        "volatility",
        "up_rate",
        "down_rate"
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col], errors="raise"
            ) / 100

    assert df["up_rate"].between(0, 1).all()
    assert df["volatility"].ge(0).all()

    return df

fed93 = prepare_regime(
    "eda/fed_regime_analysis.csv"
)

gpr93 = prepare_regime(
    "eda/gpr_risk_analysis.csv"
)

gpr93["frequency"] = "daily"

assert len(fed93) == 24
assert len(gpr93) == 24
assert "regime" in fed93.columns

fix93["fed_regime_analysis"] = fed93
fix93["gpr_risk_daily"] = gpr93

print("FED faiz rejimleri: Hazır")
print("GPR yüzde düzeltmeleri: Hazır")

# ==================================================
# 2. K DEĞERİ ANALİZİ
# ==================================================

k93 = pd.read_csv(
    ROOT / "clustering/k_analysis.csv"
)

k93["algorithm"] = "K-Means"

# Eğitim Silhouette skorları.
# K=1 için Silhouette tanımlı değildir.

k93["silhouette"] = k93["train_silhouette"]

k93 = k93.dropna(
    subset=["silhouette"]
).copy()

assert k93["silhouette"].between(-1, 1).all()

fix93["k_analysis"] = k93

print("K analizi:", len(k93), "geçerli kayıt")

# ==================================================
# 3. KÜME MERKEZLERİ VE PROFİLLERİ
# ==================================================

centers93 = pd.read_csv(
    ROOT / "clustering/kmeans_centroids.csv"
)

profiles93 = pd.read_csv(
    ROOT / "clustering/single_linkage_profiles.csv"
)

centers93["algorithm"] = "K-Means"
profiles93["algorithm"] = "Single Linkage"

features93 = [
    "return_1",
    "return_5",
    "return_20",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_14",
    "volatility_20",
    "bollinger_position"
]

# Her raporun kendi gerçek küme sayısını kullan.
# Farklı K değerleriyle üretilmiş sonuçları
# birbirine karıştırma.

for df in [centers93, profiles93]:
    df["k"] = df.groupby(
        "asset"
    )["cluster"].transform("nunique")

    assert not df.duplicated(
        ["asset", "algorithm", "k", "cluster"]
    ).any()

id_cols93 = [
    "asset",
    "algorithm",
    "k",
    "cluster"
]

centers_long93 = centers93.melt(
    id_vars=id_cols93,
    value_vars=features93,
    var_name="feature",
    value_name="value"
)

profiles_long93 = profiles93.melt(
    id_vars=id_cols93,
    value_vars=features93,
    var_name="feature",
    value_name="value"
)

fix93["cluster_centers"] = centers_long93

fix93["cluster_profiles"] = pd.concat(
    [centers_long93, profiles_long93],
    ignore_index=True
)

# ==================================================
# 4. GERÇEK KÜME BÜYÜKLÜKLERİ
# ==================================================

sizes93 = pd.concat(
    [
        centers93[id_cols93 + ["count"]],
        profiles93[id_cols93 + ["count"]]
    ],
    ignore_index=True
)

assert sizes93["count"].gt(0).all()

fix93["cluster_sizes"] = sizes93

print("K-Means merkezleri:", len(centers93))
print("Single Linkage profilleri:", len(profiles93))
print("Profil özellikleri:", len(features93))
print("Küme büyüklükleri:", len(sizes93))

# ==================================================
# 5. GÜVENLİ ARAYÜZ GÜNCELLEMESİ
# ==================================================

backup93 = BIQ_REPORTS_91.copy()

try:
    BIQ_REPORTS_91.update(fix93)

    payload93 = biq_build_payload()

    json.dumps(
        payload93,
        ensure_ascii=False,
        allow_nan=False
    )

    connected93 = payload93["premium91"]["reports"]

    for name, df in fix93.items():
        assert name in connected93

        assert len(
            connected93[name]["rows"]
        ) == len(df), f"Kayıt uyuşmazlığı: {name}"

except Exception:
    BIQ_REPORTS_91.clear()
    BIQ_REPORTS_91.update(backup93)
    raise

# ==================================================
# 6. SONUÇ RAPORU
# ==================================================

print("\n" + "=" * 65)
print("BORSAIQ — HÜCRE 9.3 SONUÇ RAPORU")
print("=" * 65)

for name, df in fix93.items():
    print(f"{name:30}: {len(df)} kayıt")

print("\nFED örnek değerleri:")
print(fed93[
    ["asset", "regime", "mean_return",
     "volatility", "up_rate"]
].head(2).to_string(index=False))

print("\nGPR örnek değerleri:")
print(gpr93[
    ["asset", "risk_level", "mean_return",
     "volatility", "up_rate"]
].head(2).to_string(index=False))

print("\nK değerleri:")
print(sorted(k93["k"].unique().tolist()))

print("\nKüme sayıları:")
print(
    sizes93.groupby(
        ["asset", "algorithm", "k"]
    )["count"].sum()
)

print("\nArayüz uyarıları:")
print(payload93["premium91"]["warnings"])

print("\nJSON kontrolü: Başarılı")
print("Yeni model eğitimi: Hayır")
print("Kaynak CSV değişikliği: Hayır")
print("HTML/CSS değişikliği: Hayır")
print("Hücre 9.3 tamamlandı.")

biq_launch_terminal()

# %% Cell 88
print("9.3 RAPOR BAĞLANTISI KONTROLÜ")
print("=" * 60)

try:
    BIQ_REPORTS_91.update(fix93)

    test93 = biq_build_payload()
    reports93 = test93["premium91"]["reports"]

    for name, df in fix93.items():
        if name in reports93:
            print(
                f"BAŞARILI: {name} | "
                f"Beklenen: {len(df)} | "
                f"Aktarılan: {len(reports93[name]['rows'])}"
            )
        else:
            print(f"EKSİK: {name}")

    print("\nArayüzün kabul ettiği raporlar:")
    print(sorted(reports93.keys()))

    print("\nTanımlı rapor isimleri:")
    print(globals().get("BIQ91_REPORT_NAMES"))

    print("\nArayüz uyarıları:")
    print(test93["premium91"]["warnings"])

finally:
    BIQ_REPORTS_91.clear()
    BIQ_REPORTS_91.update(backup93)

print("\nKontrol tamamlandı.")
print("Mevcut arayüz korundu.")

# %% Cell 89
# BORSAIQ — 9.3 BAĞLANTI ONARIMI

import re
import json

backup_reports_93 = BIQ_REPORTS_91.copy()
backup_names_93 = BIQ91_REPORT_NAMES.copy()
backup_html_93 = BIQ_HTML

try:

    # 1. Hazırlanan gerçek raporları bağla

    if "k_analysis" not in BIQ91_REPORT_NAMES:
        BIQ91_REPORT_NAMES.append("k_analysis")

    BIQ_REPORTS_91.update(fix93)

    # 2. K grafiğinin veri kaynağını düzelt

    pattern93 = (
        r"const acceptedScores=selected\.filter"
        r"\(r=>\{.*?"
        r"(?=\s*const sizes=report)"
    )

    replacement93 = """
    const kRows = report("k_analysis").filter(r =>
        match(r.asset, selectedAsset) &&
        match(r.algorithm, algorithm)
    );

    const acceptedScores = kRows.filter(r =>
        num(r.train_silhouette) !== null &&
        num(r.k) >= 2
    );

    const series = [
        {
            name: "K-Means - Eğitim",
            color: Q.gold,
            points: acceptedScores.map(r => ({
                x: num(r.k),
                y: num(r.train_silhouette),
                label: "K=" + r.k
            })).sort((a,b) => a.x-b.x)
        },
        {
            name: "K-Means - Doğrulama",
            color: Q.blue,
            points: acceptedScores.filter(r =>
                num(r.validation_silhouette) !== null
            ).map(r => ({
                x: num(r.k),
                y: num(r.validation_silhouette),
                label: "K=" + r.k
            })).sort((a,b) => a.x-b.x)
        }
    ];

    """

    new_html93, changed93 = re.subn(
        pattern93,
        lambda m: replacement93,
        BIQ_HTML,
        flags=re.DOTALL
    )

    assert changed93 == 1, (
        "K grafiği kodu bulunamadı."
    )

    BIQ_HTML = new_html93.replace(
        "K Değerine Göre Silhouette",
        "K-Means - K Değerine Göre Silhouette"
    )

    # 3. Veri aktarımını doğrula

    payload93 = biq_build_payload()

    connected93 = payload93["premium91"]["reports"]

    for name, df in fix93.items():

        assert name in connected93, name

        actual = len(connected93[name]["rows"])

        assert actual == len(df), name

        print(f"BAŞARILI: {name} | {actual} kayıt")

    json.dumps(
        payload93,
        ensure_ascii=False,
        allow_nan=False
    )

except Exception:

    BIQ_REPORTS_91.clear()
    BIQ_REPORTS_91.update(backup_reports_93)

    BIQ91_REPORT_NAMES[:] = backup_names_93

    BIQ_HTML = backup_html_93

    raise

print("\n" + "=" * 60)
print("BORSAIQ 9.3 DÜZELTME RAPORU")
print("=" * 60)

print("Rapor bağlantıları: 6/6")
print("K analizi:", len(fix93["k_analysis"]))
print("K değerleri:", sorted(k93["k"].unique()))
print("FED bağlantısı: Başarılı")
print("GPR bağlantısı: Başarılı")
print("Küme profilleri: Başarılı")
print("JSON doğrulaması: Başarılı")
print("Yeni model eğitimi: Hayır")
print("Kaynak veri değişikliği: Hayır")
print("CSS değişikliği: Hayır")

print("\nArayüz uyarıları:")
print(payload93["premium91"]["warnings"])

biq_launch_terminal()
