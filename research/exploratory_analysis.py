# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 18

import matplotlib.pyplot as plt
import pandas as pd

prices = pd.read_csv(
    PROCESSED / "asset_prices_clean.csv",
    parse_dates=["date"]
)

asset_info = {
    "gold": ("Altın", "USD / ons", "#D4A017"),
    "silver": ("Gümüş", "USD / ons", "#808080"),
    "brent": ("Brent Petrol", "USD / varil", "#2563EB"),
    "wti": ("WTI Petrol", "USD / varil", "#374151"),
    "usd_try": ("Dolar / TL", "TRY", "#16A34A"),
    "eur_try": ("Euro / TL", "TRY", "#7C3AED")
}

plt.style.use("seaborn-v0_8-whitegrid")

fig, axes = plt.subplots(
    3, 2,
    figsize=(17, 13)
)

for ax, (asset, info) in zip(
    axes.flatten(),
    asset_info.items()
):

    name, unit, color = info

    data = prices[
        prices["asset"] == asset
    ].sort_values("date")

    ax.plot(
        data["date"],
        data["value"],
        color=color,
        linewidth=1.2
    )

    ax.set_title(
        name,
        fontsize=14,
        fontweight="bold"
    )

    ax.set_ylabel(unit)
    ax.set_xlabel("Yıl")
    ax.grid(alpha=0.25)

fig.suptitle(
    "BorsaIQ — Tarihsel Fiyat Analizi",
    fontsize=21,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# %% Cell 19

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Temiz fiyat verilerini yükle

prices = pd.read_csv(
    PROCESSED / "asset_prices_clean.csv",
    parse_dates=["date"]
)

analysis = prices.sort_values(
    ["asset", "date"]
).reset_index(drop=True)

# 1. Fiyat değişimlerini hesapla

analysis["previous_value"] = (
    analysis.groupby("asset")["value"].shift(1)
)

analysis["price_change"] = (
    analysis["value"] - analysis["previous_value"]
)

# Negatif ve sıfır fiyat geçişlerinde
# standart yüzdesel getiri hesaplama

valid = (
    (analysis["previous_value"] > 0) &
    (analysis["value"] > 0)
)

analysis["return_pct"] = np.nan

analysis.loc[valid, "return_pct"] = (
    analysis.loc[valid, "price_change"] /
    analysis.loc[valid, "previous_value"]
) * 100

# 2. Son 20 gözlemin volatilitesi

analysis["volatility_20"] = (
    analysis.groupby("asset")["return_pct"]
    .transform(
        lambda s: s.rolling(
            20, min_periods=20
        ).std()
    )
)

# 3. Yükseliş ve düşüş istatistikleri

results = []

for asset, data in analysis.groupby("asset"):

    changes = data["price_change"].dropna()
    returns = data["return_pct"].dropna()

    results.append({
        "Varlık": asset_info[asset][0],
        "Ortalama Getiri (%)": returns.mean(),
        "Volatilite (%)": returns.std(),
        "En Yüksek Getiri (%)": returns.max(),
        "En Düşük Getiri (%)": returns.min(),
        "Yükseliş Oranı (%)": (changes > 0).mean() * 100,
        "Düşüş Oranı (%)": (changes < 0).mean() * 100,
        "Değişmeyen (%)": (changes == 0).mean() * 100,
        "Getiri Hesaplanamayan": int(
            data["return_pct"].isna().sum()
        )
    })

return_summary = pd.DataFrame(results)

print("GETİRİ VE VOLATİLİTE İSTATİSTİKLERİ")
display(return_summary.round(3))

# 4. Getiri grafikleri

fig, axes = plt.subplots(
    3, 2, figsize=(17, 12)
)

for ax, (asset, info) in zip(
    axes.flatten(), asset_info.items()
):

    name, unit, color = info

    data = analysis[analysis["asset"] == asset]

    ax.plot(
        data["date"],
        data["return_pct"],
        color=color,
        linewidth=0.6,
        alpha=0.8
    )

    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_title(name, fontweight="bold")
    ax.set_ylabel("Getiri (%)")
    ax.grid(alpha=0.2)

fig.suptitle(
    "BorsaIQ — Tarihsel Getiri Analizi",
    fontsize=20,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# 5. Volatilite grafikleri

fig, axes = plt.subplots(
    3, 2, figsize=(17, 12)
)

for ax, (asset, info) in zip(
    axes.flatten(), asset_info.items()
):

    name, unit, color = info

    data = analysis[analysis["asset"] == asset]

    ax.plot(
        data["date"],
        data["volatility_20"],
        color=color,
        linewidth=1
    )

    ax.fill_between(
        data["date"],
        0,
        data["volatility_20"],
        color=color,
        alpha=0.15
    )

    ax.set_title(name, fontweight="bold")
    ax.set_ylabel("Volatilite (%)")
    ax.grid(alpha=0.2)

fig.suptitle(
    "BorsaIQ — 20 Gözlemlik Volatilite Analizi",
    fontsize=20,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

print("Getiri ve volatilite analizi tamamlandı.")

# %% Cell 20

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# 1. Varlık isimleri

labels = {
    "gold": "Altın",
    "silver": "Gümüş",
    "brent": "Brent Petrol",
    "wti": "WTI Petrol",
    "usd_try": "Dolar / TL",
    "eur_try": "Euro / TL"
}

# 2. Fiyatları tarih bazında hizala

price_matrix = prices.pivot(
    index="date",
    columns="asset",
    values="value"
).sort_index()

price_matrix = price_matrix[list(labels)]

# Altı varlığın ortak gözlem tarihleri
common_prices = price_matrix.dropna().copy()

# Aynı başlangıç ve bitiş tarihleriyle getiri
previous = common_prices.shift(1)

return_matrix = (
    (common_prices - previous) / previous
) * 100

# Negatif veya sıfır fiyat geçişlerini dışarıda bırak
return_matrix = return_matrix.where(
    (common_prices > 0) & (previous > 0)
)

return_matrix = return_matrix.replace(
    [np.inf, -np.inf], np.nan
).dropna()

price_matrix = common_prices.rename(columns=labels)
return_matrix = return_matrix.rename(columns=labels)

print("ORTAK ANALİZ DÖNEMİ")
print("Başlangıç:", return_matrix.index.min().date())
print("Bitiş:", return_matrix.index.max().date())
print("Ortak getiri kaydı:", len(return_matrix))

# 3. Korelasyon matrisleri

price_corr = price_matrix.corr(method="pearson")

return_corr = return_matrix.corr(method="pearson")

spearman_corr = return_matrix.corr(method="spearman")

# 4. Korelasyon tabloları

print("\nFİYAT KORELASYONU")
display(price_corr.round(3))

print("\nGETİRİ KORELASYONU — PEARSON")
display(return_corr.round(3))

print("\nGETİRİ KORELASYONU — SPEARMAN")
display(spearman_corr.round(3))

# 5. Isı haritaları

fig, axes = plt.subplots(
    1, 3, figsize=(24, 7)
)

matrices = [
    (price_corr, "Fiyat Korelasyonu"),
    (return_corr, "Getiri Korelasyonu - Pearson"),
    (spearman_corr, "Getiri Korelasyonu - Spearman")
]

for ax, (matrix, title) in zip(axes, matrices):

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )

fig.suptitle(
    "BorsaIQ — Varlıklar Arası Korelasyon Analizi",
    fontsize=20,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

# 6. Varlık çiftlerini sırala

pairs = []

for i in range(len(return_corr.columns)):
    for j in range(i + 1, len(return_corr.columns)):

        first = return_corr.columns[i]
        second = return_corr.columns[j]

        pairs.append({
            "Varlık 1": first,
            "Varlık 2": second,
            "Pearson": return_corr.iloc[i, j],
            "Spearman": spearman_corr.iloc[i, j]
        })

correlation_pairs = pd.DataFrame(pairs)

correlation_pairs = correlation_pairs.sort_values(
    "Pearson", ascending=False
)

print("\nVARLIKLAR ARASI İLİŞKİ SIRALAMASI")
display(correlation_pairs.round(3))

print("\nKorelasyon analizi tamamlandı.")

# %% Cell 21

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Birleştirilmiş verileri yükle

economic = pd.read_csv(
    PROCESSED / "asset_macro_asof.csv",
    parse_dates=["date"]
)

economic = economic.sort_values(
    ["asset", "date"]
).reset_index(drop=True)

# 2. Gelecek gözlemin getirisini hesapla

economic["next_value"] = (
    economic.groupby("asset")["value"].shift(-1)
)

valid = (
    (economic["value"] > 0) &
    (economic["next_value"] > 0)
)

economic["next_return"] = np.nan

economic.loc[valid, "next_return"] = (
    economic.loc[valid, "next_value"] /
    economic.loc[valid, "value"] - 1
) * 100

# 3. Ekonomik göstergeler

indicators = {
    "FEDFUNDS": "FED Faizi",
    "CPIAUCSL": "ABD TÜFE",
    "inflation_monthly": "Aylık Enflasyon",
    "inflation_yearly": "Yıllık Enflasyon",
    "DTWEXBGS": "Dolar Endeksi"
}

# 4. Korelasyonları hesapla

records = []

for asset, data in economic.groupby("asset"):

    for column, indicator in indicators.items():

        pair = data[
            [column, "next_return"]
        ].dropna()

        if len(pair) >= 30:

            pearson = pair[column].corr(
                pair["next_return"],
                method="pearson"
            )

            spearman = pair[column].corr(
                pair["next_return"],
                method="spearman"
            )

            records.append({
                "Varlık": labels[asset],
                "Gösterge": indicator,
                "Pearson": pearson,
                "Spearman": spearman,
                "Kayıt Sayısı": len(pair)
            })

economic_corr = pd.DataFrame(records)

print("EKONOMİK GÖSTERGE İLİŞKİLERİ")
display(economic_corr.round(4))

# 5. Korelasyon matrisleri

pearson_matrix = economic_corr.pivot(
    index="Varlık",
    columns="Gösterge",
    values="Pearson"
)

spearman_matrix = economic_corr.pivot(
    index="Varlık",
    columns="Gösterge",
    values="Spearman"
)

fig, axes = plt.subplots(
    1, 2, figsize=(18, 6)
)

for ax, matrix, title in zip(
    axes,
    [pearson_matrix, spearman_matrix],
    ["Pearson Korelasyonu",
     "Spearman Korelasyonu"]
):

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(title, fontweight="bold")

fig.suptitle(
    "BorsaIQ — Ekonomik Göstergeler ve Sonraki Getiri",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.show()

# 6. En güçlü ilişkileri göster

strongest = economic_corr.copy()

strongest["Mutlak Korelasyon"] = (
    strongest["Pearson"].abs()
)

strongest = strongest.sort_values(
    "Mutlak Korelasyon",
    ascending=False
)

print("\nEN GÜÇLÜ 10 EKONOMİK İLİŞKİ")
display(strongest.head(10).round(4))

# 7. FED faiz seviyelerine göre fiyat hareketleri

economic["fed_regime"] = pd.cut(
    economic["FEDFUNDS"],
    bins=[-np.inf, 1, 3, 5, np.inf],
    labels=[
        "Düşük Faiz",
        "Orta Faiz",
        "Yüksek Faiz",
        "Çok Yüksek Faiz"
    ]
)

fed_analysis = economic.dropna(
    subset=["next_return", "fed_regime"]
).groupby(
    ["asset", "fed_regime"],
    observed=True
).agg(
    Kayit=("next_return", "size"),
    Ortalama_Getiri=("next_return", "mean"),
    Volatilite=("next_return", "std"),
    Yukselis_Orani=(
        "next_return",
        lambda s: (s > 0).mean() * 100
    )
).reset_index()

fed_analysis["asset"] = (
    fed_analysis["asset"].map(labels)
)

print("\nFED FAİZ DÖNEMLERİNE GÖRE ANALİZ")
display(fed_analysis.round(3))

# 8. Faiz dönemlerine göre grafik

plt.figure(figsize=(15, 6))

sns.barplot(
    data=fed_analysis,
    x="asset",
    y="Ortalama_Getiri",
    hue="fed_regime"
)

plt.axhline(0, color="black", linewidth=0.8)

plt.title(
    "FED Faiz Dönemlerine Göre Ortalama Sonraki Getiri",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Varlık")
plt.ylabel("Ortalama Getiri (%)")
plt.legend(title="Faiz Dönemi")
plt.tight_layout()
plt.show()

print("\nEkonomik gösterge analizi tamamlandı.")

# %% Cell 22

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Jeopolitik risk göstergeleri

gpr_indicators = {
    "GPRD": "Günlük Küresel Risk",
    "GPRD_ACT": "Jeopolitik Olaylar",
    "GPRD_THREAT": "Jeopolitik Tehditler",
    "GPRH": "Aylık Küresel Risk",
    "GPRHT": "Aylık Tehditler",
    "GPRHA": "Aylık Olaylar",
    "GPRC_TUR": "Türkiye Riski"
}

risk_data = economic.copy()

# 2. Risk ve sonraki getiri ilişkileri

gpr_records = []

for asset, data in risk_data.groupby("asset"):

    for column, name in gpr_indicators.items():

        pair = data[
            [column, "next_return"]
        ].dropna()

        if len(pair) >= 30:

            gpr_records.append({
                "Varlık": labels[asset],
                "Gösterge": name,
                "Pearson": pair[column].corr(
                    pair["next_return"],
                    method="pearson"
                ),
                "Spearman": pair[column].corr(
                    pair["next_return"],
                    method="spearman"
                ),
                "Kayıt Sayısı": len(pair)
            })

gpr_corr = pd.DataFrame(gpr_records)

print("JEOPOLİTİK RİSK KORELASYONLARI")
display(gpr_corr.round(4))

# 3. Korelasyon ısı haritaları

fig, axes = plt.subplots(
    1, 2, figsize=(22, 7)
)

for ax, method in zip(
    axes, ["Pearson", "Spearman"]
):

    matrix = gpr_corr.pivot(
        index="Varlık",
        columns="Gösterge",
        values=method
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(
        method + " Korelasyonu",
        fontweight="bold"
    )

fig.suptitle(
    "BorsaIQ — Jeopolitik Risk ve Fiyat Hareketleri",
    fontsize=19,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

# 4. Risk seviyelerini belirle
# Her benzersiz GPR gözlemini bir kez kullan

unique_risk = risk_data[
    ["gpr_daily_available_date", "GPRD"]
].dropna().drop_duplicates(
    "gpr_daily_available_date"
)

q25, q75, q90 = unique_risk["GPRD"].quantile(
    [0.25, 0.75, 0.90]
)

risk_data["risk_level"] = pd.cut(
    risk_data["GPRD"],
    bins=[-np.inf, q25, q75, q90, np.inf],
    labels=[
        "Düşük Risk",
        "Normal Risk",
        "Yüksek Risk",
        "Çok Yüksek Risk"
    ]
)

print("\nJEOPOLİTİK RİSK EŞİKLERİ")
print("Düşük risk üst sınırı:", round(q25, 2))
print("Normal risk üst sınırı:", round(q75, 2))
print("Yüksek risk üst sınırı:", round(q90, 2))

# 5. Risk seviyelerine göre fiyat davranışları

risk_summary = risk_data.dropna(
    subset=["next_return", "risk_level"]
).groupby(
    ["asset", "risk_level"],
    observed=True
).agg(
    Kayit=("next_return", "size"),
    Ortalama_Getiri=("next_return", "mean"),
    Medyan_Getiri=("next_return", "median"),
    Volatilite=("next_return", "std"),
    Yukselis_Orani=(
        "next_return",
        lambda s: (s > 0).mean() * 100
    ),
    Dusus_Orani=(
        "next_return",
        lambda s: (s < 0).mean() * 100
    )
).reset_index()

risk_summary["asset"] = (
    risk_summary["asset"].map(labels)
)

print("\nRİSK SEVİYELERİNE GÖRE FİYAT DAVRANIŞLARI")
display(risk_summary.round(3))

# 6. Risk seviyelerine göre grafikler

fig, axes = plt.subplots(
    3, 1, figsize=(16, 17)
)

metrics = [
    ("Ortalama_Getiri", "Ortalama Sonraki Getiri (%)"),
    ("Volatilite", "Volatilite (%)"),
    ("Yukselis_Orani", "Yükseliş Sıklığı (%)")
]

palette = [
    "#16A34A",
    "#2563EB",
    "#F59E0B",
    "#DC2626"
]

for ax, (column, title) in zip(
    axes, metrics
):

    sns.barplot(
        data=risk_summary,
        x="asset",
        y=column,
        hue="risk_level",
        palette=palette,
        errorbar=None,
        ax=ax
    )

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("")
    ax.set_ylabel("%")
    ax.legend(title="Risk Seviyesi")

    if column == "Yukselis_Orani":
        ax.axhline(
            50,
            color="black",
            linestyle="--",
            alpha=0.6
        )

    if column == "Ortalama_Getiri":
        ax.axhline(0, color="black", linewidth=0.8)

fig.suptitle(
    "BorsaIQ — Jeopolitik Risk Dönemleri Analizi",
    fontsize=20,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# 7. EDA sonuçlarını Drive'a kaydet

EDA_DIR = ROOT / "reports" / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

return_summary.to_csv(
    EDA_DIR / "return_volatility.csv",
    index=False
)

price_corr.to_csv(
    EDA_DIR / "price_correlation.csv"
)

return_corr.to_csv(
    EDA_DIR / "return_correlation_pearson.csv"
)

spearman_corr.to_csv(
    EDA_DIR / "return_correlation_spearman.csv"
)

economic_corr.to_csv(
    EDA_DIR / "economic_correlation.csv",
    index=False
)

fed_analysis.to_csv(
    EDA_DIR / "fed_regime_analysis.csv",
    index=False
)

gpr_corr.to_csv(
    EDA_DIR / "gpr_correlation.csv",
    index=False
)

risk_summary.to_csv(
    EDA_DIR / "gpr_risk_analysis.csv",
    index=False
)

print("\nEDA raporları kaydedildi:", EDA_DIR)
print("Jeopolitik risk analizi tamamlandı.")
print("KEŞİFSEL VERİ ANALİZİ TAMAMLANDI.")
