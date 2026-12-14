# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 24

import pandas as pd
import numpy as np

# 1. Birleştirilmiş veriyi yükle

features = pd.read_csv(
    PROCESSED / "asset_macro_asof.csv",
    parse_dates=["date"]
)

features = features.sort_values(
    ["asset", "date"]
).reset_index(drop=True)

initial_columns = len(features.columns)

# 2. Geçmiş fiyatlar ve getiriler

for period in [1, 3, 5, 10, 20]:

    previous = features.groupby(
        "asset"
    )["value"].shift(period)

    features[f"price_lag_{period}"] = previous

    valid = (
        (features["value"] > 0) &
        (previous > 0)
    )

    features[f"return_{period}"] = np.nan

    features.loc[valid, f"return_{period}"] = (
        features.loc[valid, "value"] /
        previous.loc[valid] - 1
    ) * 100

# 3. Hareketli ortalamalar

for window in [5, 10, 20, 50, 200]:

    features[f"sma_{window}"] = (
        features.groupby("asset")["value"]
        .transform(
            lambda s: s.rolling(
                window,
                min_periods=window
            ).mean()
        )
    )

    average = features[f"sma_{window}"]

    features[f"sma_distance_{window}"] = (
        (features["value"] / average - 1) * 100
    ).where(
        (average > 0) &
        (features["value"] > 0)
    )

# 4. Üstel hareketli ortalamalar

for window in [12, 26]:

    features[f"ema_{window}"] = (
        features.groupby("asset")["value"]
        .transform(
            lambda s: s.ewm(
                span=window,
                adjust=False,
                min_periods=window
            ).mean()
        )
    )

# 5. MACD göstergesi

features["macd"] = (
    features["ema_12"] - features["ema_26"]
)

features["macd_signal"] = (
    features.groupby("asset")["macd"]
    .transform(
        lambda s: s.ewm(
            span=9,
            adjust=False,
            min_periods=9
        ).mean()
    )
)

features["macd_histogram"] = (
    features["macd"] -
    features["macd_signal"]
)

# 6. RSI göstergesi

def calculate_rsi(series, period=14):

    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    rs = avg_gain / avg_loss

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100
    )

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain == 0),
        50
    )

    return rsi

features["rsi_14"] = (
    features.groupby("asset")["value"]
    .transform(calculate_rsi)
)

# 7. Hareketli volatilite

for window in [5, 10, 20, 50]:

    features[f"volatility_{window}"] = (
        features.groupby("asset")["return_1"]
        .transform(
            lambda s: s.rolling(
                window,
                min_periods=window
            ).std()
        )
    )

# 8. Bollinger bantları

rolling_std = (
    features.groupby("asset")["value"]
    .transform(
        lambda s: s.rolling(
            20, min_periods=20
        ).std()
    )
)

features["bollinger_upper"] = (
    features["sma_20"] + 2 * rolling_std
)

features["bollinger_lower"] = (
    features["sma_20"] - 2 * rolling_std
)

band_range = (
    features["bollinger_upper"] -
    features["bollinger_lower"]
)

features["bollinger_position"] = (
    (features["value"] -
     features["bollinger_lower"]) /
    band_range.replace(0, np.nan)
)

# 9. Takvim özellikleri

features["year"] = features["date"].dt.year
features["month"] = features["date"].dt.month
features["day_of_week"] = (
    features["date"].dt.dayofweek
)

# 10. Sonsuz değerleri temizle

features = features.replace(
    [np.inf, -np.inf],
    np.nan
)

# 11. Sonuçları göster

new_columns = features.columns[initial_columns:]

print("ÖZELLİK MÜHENDİSLİĞİ ÖZETİ")
print("Toplam kayıt:", len(features))
print("Önceki sütun sayısı:", initial_columns)
print("Yeni özellik sayısı:", len(new_columns))
print("Toplam sütun:", len(features.columns))

feature_summary = pd.DataFrame({
    "Özellik": new_columns,
    "Eksik Kayıt": [
        features[c].isna().sum()
        for c in new_columns
    ],
    "Eksik Oranı (%)": [
        features[c].isna().mean() * 100
        for c in new_columns
    ]
})

display(feature_summary.round(3))

print("\nÖRNEK TEKNİK GÖSTERGELER")

display(
    features[
        [
            "date", "asset", "value",
            "return_1", "return_5",
            "sma_20", "rsi_14",
            "macd", "volatility_20",
            "bollinger_position"
        ]
    ].tail(12).round(4)
)

print("\nTeknik özellikler oluşturuldu.")

# %% Cell 25

import pandas as pd
import numpy as np

before_count = len(features.columns)

# 1. Ekonomik göstergelerin geçmiş değişimleri

macro_columns = [
    "FEDFUNDS",
    "CPIAUCSL",
    "inflation_monthly",
    "inflation_yearly",
    "DTWEXBGS"
]

for column in macro_columns:

    for period in [5, 20]:

        previous = features.groupby(
            "asset"
        )[column].shift(period)

        features[f"{column}_change_{period}"] = (
            features[column] - previous
        )

# 2. FED faiz kategorileri

features["fed_regime"] = pd.cut(
    features["FEDFUNDS"],
    bins=[-np.inf, 1, 3, 5, np.inf],
    labels=[0, 1, 2, 3]
).astype(float)

# 3. Enflasyon eğilimi

features["inflation_trend"] = (
    features["inflation_yearly"] -
    features.groupby("asset")[
        "inflation_yearly"
    ].shift(20)
)

# 4. Yaklaşık reel faiz

features["real_interest_rate"] = (
    features["FEDFUNDS"] -
    features["inflation_yearly"]
)

# 5. Dolar endeksi değişimi

for period in [1, 5, 20]:

    previous = features.groupby(
        "asset"
    )["DTWEXBGS"].shift(period)

    features[f"dollar_return_{period}"] = (
        (features["DTWEXBGS"] / previous - 1) * 100
    ).where(previous > 0)

# 6. Jeopolitik risk değişimleri

gpr_columns = [
    "GPRD",
    "GPRD_ACT",
    "GPRD_THREAT",
    "GPRH",
    "GPRC_TUR"
]

for column in gpr_columns:

    for period in [5, 20]:

        previous = features.groupby(
            "asset"
        )[column].shift(period)

        features[f"{column}_change_{period}"] = (
            features[column] - previous
        )

# 7. Hareketli jeopolitik risk ortalamaları

for window in [5, 20, 50]:

    features[f"gpr_mean_{window}"] = (
        features.groupby("asset")["GPRD"]
        .transform(
            lambda s: s.rolling(
                window,
                min_periods=window
            ).mean()
        )
    )

# 8. Jeopolitik risk volatilitesi

features["gpr_volatility_20"] = (
    features.groupby("asset")["GPRD"]
    .transform(
        lambda s: s.rolling(
            20, min_periods=20
        ).std()
    )
)

# 9. Risk seviyesinin geçmiş ortalamadan sapması

features["gpr_deviation_20"] = (
    features["GPRD"] -
    features["gpr_mean_20"]
)

# 10. Jeopolitik tehdit ve olay farkı

features["gpr_threat_action_gap"] = (
    features["GPRD_THREAT"] -
    features["GPRD_ACT"]
)

# 11. Riskte ani artış göstergesi

risk_threshold = (
    features.groupby("asset")["GPRD"]
    .transform(
        lambda s: s.shift(1).rolling(
            50, min_periods=50
        ).quantile(0.90)
    )
)

features["gpr_risk_spike"] = (
    features["GPRD"] > risk_threshold
).astype(float).where(
    risk_threshold.notna() &
    features["GPRD"].notna()
)

# 12. Ekonomik veri bulunabilirliği

features["dollar_index_available"] = (
    features["DTWEXBGS"].notna().astype(int)
)

features["inflation_available"] = (
    features["inflation_yearly"].notna().astype(int)
)

# 13. Sonsuz değerleri temizle

features = features.replace(
    [np.inf, -np.inf], np.nan
)

# 14. Yeni özellikleri raporla

new_macro_features = features.columns[before_count:]

macro_feature_summary = pd.DataFrame({
    "Özellik": new_macro_features,
    "Eksik Kayıt": [
        features[c].isna().sum()
        for c in new_macro_features
    ],
    "Eksik Oranı (%)": [
        features[c].isna().mean() * 100
        for c in new_macro_features
    ]
})

print("EKONOMİK VE JEOPOLİTİK ÖZELLİKLER")
print("Toplam kayıt:", len(features))
print("Önceki sütun sayısı:", before_count)
print("Yeni özellik sayısı:", len(new_macro_features))
print("Toplam sütun:", len(features.columns))

display(macro_feature_summary.round(3))

print("\nÖRNEK ÖZELLİKLER")

display(
    features[
        [
            "date",
            "asset",
            "FEDFUNDS",
            "fed_regime",
            "real_interest_rate",
            "inflation_trend",
            "GPRD",
            "gpr_mean_20",
            "gpr_volatility_20",
            "gpr_risk_spike"
        ]
    ].tail(12).round(4)
)

assert len(features) == 35667
assert not features.duplicated(
    ["date", "asset"]
).any()

print("\nEkonomik ve jeopolitik özellikler oluşturuldu.")

# %% Cell 26

import pandas as pd
import numpy as np

features = features.sort_values(
    ["asset", "date"]
).reset_index(drop=True)

before_count = len(features.columns)

HORIZONS = [1, 5, 20]

for horizon in HORIZONS:

    grouped = features.groupby("asset")

    future_price = grouped["value"].shift(-horizon)
    future_date = grouped["date"].shift(-horizon)

    current_price = features["value"]

    # Gelecekteki fiyat ve hedef tarihi
    features[f"target_price_{horizon}"] = future_price
    features[f"target_date_{horizon}"] = future_date

    # Negatif fiyat geçişlerinde yüzde getiri hesaplama
    valid_return = (
        (current_price > 0) &
        (future_price > 0)
    )

    features[f"target_return_{horizon}"] = (
        (future_price / current_price - 1) * 100
    ).where(valid_return)

    # Üç sınıflı yön tahmini
    direction = pd.Series(
        np.nan, index=features.index
    )

    valid_price = future_price.notna()

    direction.loc[
        valid_price & (future_price > current_price)
    ] = 1

    direction.loc[
        valid_price & (future_price < current_price)
    ] = -1

    direction.loc[
        valid_price & (future_price == current_price)
    ] = 0

    features[f"target_direction_{horizon}"] = direction

    # İkili sınıflandırma
    features[f"target_up_{horizon}"] = (
        (direction == 1).astype(float)
        .where(direction.notna())
    )

# Hedef sütunlarının özeti
target_columns = [
    c for c in features.columns
    if c.startswith("target_")
]

print("TAHMİN HEDEFLERİ ÖZETİ")
print("Toplam kayıt:", len(features))
print("Yeni hedef sütunu:", len(target_columns))
print("Toplam sütun:", len(features.columns))

# Varlık bazında hedef dağılımları
results = []

for asset, group in features.groupby("asset"):

    for horizon in HORIZONS:

        target = group[
            f"target_direction_{horizon}"
        ].dropna()

        results.append({
            "Varlık": asset,
            "Tahmin Ufku": horizon,
            "Geçerli Hedef": len(target),
            "Yükseliş (%)": (target == 1).mean() * 100,
            "Düşüş (%)": (target == -1).mean() * 100,
            "Değişmeyen (%)": (target == 0).mean() * 100,
            "Eksik Hedef": len(group) - len(target)
        })

target_summary = pd.DataFrame(results)

print("\nVARLIK BAZINDA HEDEF DAĞILIMLARI")
display(target_summary.round(3))

print("\nÖRNEK TAHMİN HEDEFLERİ")

display(
    features[
        [
            "date",
            "asset",
            "value",
            "target_price_1",
            "target_return_1",
            "target_direction_1",
            "target_return_5",
            "target_return_20"
        ]
    ].tail(25).round(4)
)

# Hedef tarihleri geçmişte olamaz
for horizon in HORIZONS:

    valid = features[
        f"target_date_{horizon}"
    ].notna()

    assert (
        features.loc[
            valid, f"target_date_{horizon}"
        ] > features.loc[valid, "date"]
    ).all()

assert len(features) == 35667

print("\nTahmin hedefleri başarıyla oluşturuldu.")

# %% Cell 27

import pandas as pd
import numpy as np
import json
from pathlib import Path

# 1. Kayıt klasörleri
ROOT = Path("/content/drive/MyDrive/BorsaIQ")
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports/features"

PROCESSED.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

# 2. Kronolojik sıralama
features["date"] = pd.to_datetime(features["date"])

features = features.sort_values(
    ["asset", "date"]
).reset_index(drop=True)

HORIZONS = [1, 5, 20]

# 3. Model girdilerini belirle
target_columns = [
    c for c in features.columns
    if c.startswith("target_")
]

technical_columns = [
    c for c in features.columns
    if c.startswith((
        "price_lag_",
        "return_",
        "sma_",
        "ema_",
        "macd",
        "rsi_",
        "volatility_",
        "bollinger_"
    ))
]

price_features = [
    "value",
    "month",
    "day_of_week"
] + technical_columns

macro_features = [
    c for c in features.select_dtypes(
        include="number"
    ).columns
    if c not in price_features
    and c not in target_columns
    and c != "year"
]

# 4. Özellik grupları
feature_groups = {
    "price_only": price_features,
    "price_macro_experimental": (
        price_features + macro_features
    )
}

# Dolar endeksi olmayan uzun tarihsel dönem
feature_groups["price_macro_without_dollar"] = [
    c for c in feature_groups[
        "price_macro_experimental"
    ]
    if not c.startswith((
        "DTWEXBGS",
        "dollar_"
    ))
]

# 5. Hedef sütunlarının girdi olmadığını doğrula
for columns in feature_groups.values():

    assert not any(
        c.startswith("target_")
        for c in columns
    )

# 6. Varlık bazında kronolojik bölme
features["split"] = ""

for asset, group in features.groupby("asset"):

    n = len(group)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    features.loc[
        group.index[:train_end], "split"
    ] = "train"

    features.loc[
        group.index[train_end:validation_end],
        "split"
    ] = "validation"

    features.loc[
        group.index[validation_end:], "split"
    ] = "test"

# 7. Hedef tarihlerini kontrol et
# Bölümler arasındaki hedef çakışmalarını önle
split_results = []

for horizon in HORIZONS:

    date_col = f"target_date_{horizon}"

    features[date_col] = pd.to_datetime(
        features[date_col]
    )

    split_col = f"split_{horizon}"

    features[split_col] = features["split"]

    for asset, group in features.groupby("asset"):

        validation_start = group.loc[
            group["split"] == "validation",
            "date"
        ].min()

        test_start = group.loc[
            group["split"] == "test",
            "date"
        ].min()

        train_overlap = (
            (group["split"] == "train") &
            (group[date_col] >= validation_start)
        )

        validation_overlap = (
            (group["split"] == "validation") &
            (group[date_col] >= test_start)
        )

        excluded = (
            train_overlap |
            validation_overlap |
            group[date_col].isna()
        )

        features.loc[
            group.index[excluded], split_col
        ] = "excluded"

        for split in [
            "train",
            "validation",
            "test",
            "excluded"
        ]:

            subset = features.loc[
                group.index
            ]

            subset = subset[
                subset[split_col] == split
            ]

            split_results.append({
                "Varlık": asset,
                "Tahmin Ufku": horizon,
                "Bölüm": split,
                "Kayıt": len(subset),
                "Başlangıç": subset["date"].min(),
                "Bitiş": subset["date"].max()
            })

# 8. Bölüm özeti
split_summary = pd.DataFrame(split_results)

print("EĞİTİM, DOĞRULAMA VE TEST DAĞILIMI")

display(
    split_summary.pivot_table(
        index=["Varlık", "Tahmin Ufku"],
        columns="Bölüm",
        values="Kayıt",
        aggfunc="sum",
        fill_value=0
    )
)

# 9. Özellik gruplarının özeti
print("\nMODEL ÖZELLİK GRUPLARI")

display(pd.DataFrame([
    {
        "Grup": name,
        "Özellik Sayısı": len(columns)
    }
    for name, columns in feature_groups.items()
]))

# 10. Veri sızıntısı kontrolleri
for asset, group in features.groupby("asset"):

    for horizon in HORIZONS:

        split_col = f"split_{horizon}"
        date_col = f"target_date_{horizon}"

        train = group[group[split_col] == "train"]

        val = group[
            group[split_col] == "validation"
        ]

        test = group[group[split_col] == "test"]

        assert train[date_col].max() < val["date"].min()
        assert val[date_col].max() < test["date"].min()

assert len(features) == 35667

assert not features.duplicated(
    ["date", "asset"]
).any()

# 11. Dosyaları kaydet
features.to_csv(
    PROCESSED / "borsaiq_features.csv",
    index=False
)

split_summary.to_csv(
    REPORTS / "split_summary.csv",
    index=False
)

target_summary.to_csv(
    REPORTS / "target_summary.csv",
    index=False
)

with open(
    REPORTS / "feature_groups.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        feature_groups,
        f,
        ensure_ascii=False,
        indent=4
    )

print("\nSON DURUM")
print("Toplam kayıt:", len(features))
print("Toplam sütun:", len(features.columns))
print("Kayıt klasörü:", PROCESSED)
print("Rapor klasörü:", REPORTS)
print("Kronolojik veri sızıntısı kontrolleri: BAŞARILI")

print("\nÖZELLİK MÜHENDİSLİĞİ TAMAMLANDI.")
