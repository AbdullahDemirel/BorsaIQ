# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 12

import pandas as pd
import numpy as np
import zipfile

from pathlib import Path
from IPython.display import display
from google.colab import drive

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BorsaIQ")
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

PROCESSED.mkdir(parents=True, exist_ok=True)

names = [
    "commodity-prices.csv",
    "archive (2).zip",
    "CPIAUCSL.csv",
    "DTWEXBGS.csv",
    "FEDFUNDS.csv",
    "EVDS_13-12-2026.xlsx",
    "data_gpr_daily_recent.xls",
    "data_gpr_export.xls"
]

records = []

for name in names:
    path = RAW / name

    records.append({
        "Dosya": name,
        "Boyut (MB)": round(
            path.stat().st_size / 1024**2, 2
        ) if path.exists() else 0,
        "Durum": "Hazır" if path.is_file() else "Eksik"
    })

display(pd.DataFrame(records))

missing = [
    name for name in names
    if not (RAW / name).is_file()
]

if missing:
    raise FileNotFoundError(f"Eksik dosyalar: {missing}")

print("8/8 veri kaynağı hazır.")
print("Veri temizleme işlemine başlanabilir.")

# %% Cell 13

# Ham veri dosyalarını oku

commodity_raw = pd.read_csv(RAW / "commodity-prices.csv")

fred_raw = {
    name: pd.read_csv(RAW / f"{name}.csv")
    for name in ["CPIAUCSL", "DTWEXBGS", "FEDFUNDS"]
}

evds_raw = pd.read_excel(
    RAW / "EVDS_13-12-2026.xlsx",
    sheet_name="EVDS"
)

gpr_daily_raw = pd.read_excel(
    RAW / "data_gpr_daily_recent.xls",
    sheet_name="Sheet1",
    engine="xlrd"
)

gpr_month_raw = pd.read_excel(
    RAW / "data_gpr_export.xls",
    sheet_name="Sheet1",
    engine="xlrd"
)

# ZIP içerisindeki döviz verisini oku

with zipfile.ZipFile(RAW / "archive (2).zip") as z:
    historical = [
        name for name in z.namelist()
        if Path(name).name.lower() == "historical data.csv"
    ]

    if len(historical) != 1:
        raise ValueError(z.namelist())

    with z.open(historical[0]) as f:
        fx_reference_raw = pd.read_csv(f)

# Veri setlerini bir araya getir

tables = {
    "Emtia": commodity_raw,
    "TCMB Döviz": evds_raw,
    "Kaggle Döviz": fx_reference_raw,
    "GPR Günlük": gpr_daily_raw,
    "GPR Aylık": gpr_month_raw,
    **fred_raw
}

# Temizlik öncesi veri kalitesi

summary = []

for name, df in tables.items():
    summary.append({
        "Veri Seti": name,
        "Satır": len(df),
        "Sütun": len(df.columns),
        "Eksik Hücre": int(df.isna().sum().sum()),
        "Tekrar Eden Satır": int(df.duplicated().sum())
    })

print("TEMİZLİK ÖNCESİ VERİ KALİTESİ")
display(pd.DataFrame(summary))

# Gerçek sütun isimleri ve örnek kayıtlar

for name, df in tables.items():
    print("\n" + "=" * 60)
    print(name)
    print("Sütunlar:", df.columns.tolist())
    display(df.head(3))

print("\n8 veri seti başarıyla okundu.")

# %% Cell 14

# Tarih ve sayısal değer temizleme fonksiyonları

def dates(series, dayfirst=False):
    return pd.to_datetime(
        series.astype("string").str.strip(),
        format="mixed",
        dayfirst=dayfirst,
        errors="coerce"
    ).dt.normalize()


def number(series):
    result = pd.to_numeric(series, errors="coerce")
    return result.replace([np.inf, -np.inf], np.nan)


def clean(df, date_col, values,
          dayfirst=False, positive=(), cutoff=None):

    out = df[[date_col, *values]].copy()
    out = out.rename(columns={date_col: "date"})

    out["date"] = dates(
        out["date"],
        dayfirst=dayfirst
    )

    for col in values:
        out[col] = number(out[col])

        if col in positive:
            out.loc[out[col] <= 0, col] = np.nan

    out = out.dropna(subset=["date"])

    if cutoff is not None:
        out = out[out["date"] <= pd.Timestamp(cutoff)]

    # Aynı tarihte farklı değerler varsa dur
    conflicts = (
        out.groupby("date")[values]
        .nunique(dropna=True)
        .gt(1)
        .any(axis=1)
    )

    if conflicts.any():
        raise ValueError("Çelişen tarih kayıtları bulundu.")

    # Aynı tarihteki uyumlu kayıtları birleştir
    out = (
        out.groupby("date", as_index=False)[values]
        .first()
        .sort_values("date")
        .reset_index(drop=True)
    )

    return out


# 1. Emtia verilerini temizle

symbols = {
    "GC=F": "gold",
    "SI=F": "silver",
    "BZ=F": "brent",
    "CL=F": "wti"
}

assets = []
quality = []

for symbol, asset in symbols.items():

    raw_asset = commodity_raw[
        commodity_raw["symbol"] == symbol
    ].copy()

    if raw_asset.empty:
        raise ValueError(f"Varlık bulunamadı: {symbol}")

    # WTI negatif fiyatlarını koru
    positive = [] if asset == "wti" else ["close"]

    part = clean(
        raw_asset,
        "date",
        ["close"],
        positive=positive
    )

    part = part.rename(columns={"close": "value"})
    part = part.dropna(subset=["value"])
    part["asset"] = asset

    assets.append(part)

    quality.append({
        "Varlık": asset,
        "Önceki Satır": len(raw_asset),
        "Temiz Satır": len(part),
        "Çıkarılan": len(raw_asset) - len(part)
    })


# 2. TCMB döviz verilerini temizle

evds_cols = [
    "TP_DK_USD_A_YTL",
    "TP_DK_EUR_A_YTL"
]

evds = clean(
    evds_raw,
    "Tarih",
    evds_cols,
    dayfirst=True,
    positive=evds_cols,
    cutoff="2026-12-13"
)

for column, asset in zip(
    evds_cols, ["usd_try", "eur_try"]
):

    part = evds[["date", column]].copy()
    part = part.rename(columns={column: "value"})
    part = part.dropna(subset=["value"])
    part["asset"] = asset

    assets.append(part)

    quality.append({
        "Varlık": asset,
        "Önceki Satır": len(evds_raw),
        "Temiz Satır": len(part),
        "Çıkarılan": len(evds_raw) - len(part)
    })


# 3. Altı varlığı tek tabloda birleştir

prices = (
    pd.concat(assets, ignore_index=True)
    [["date", "asset", "value"]]
    .sort_values(["date", "asset"])
    .reset_index(drop=True)
)

assert prices["asset"].nunique() == 6
assert not prices.duplicated(["date", "asset"]).any()
assert not prices.isna().any().any()


# 4. Temizlik sonuçlarını göster

print("TEMİZLİK ÖNCESİ VE SONRASI")
display(pd.DataFrame(quality))

print("\nVARLIK BAZINDA VERİ ÖZETİ")

display(
    prices.groupby("asset").agg(
        Kayit_Sayisi=("value", "size"),
        Baslangic=("date", "min"),
        Bitis=("date", "max"),
        Minimum=("value", "min"),
        Maksimum=("value", "max"),
        Ortalama=("value", "mean")
    ).round(4)
)

print("\nNEGATİF WTI FİYAT KAYITLARI")

display(
    prices[
        (prices["asset"] == "wti") &
        (prices["value"] < 0)
    ]
)

print("\nTEMİZ VERİ ÖRNEĞİ")
display(prices.head(10))

print("\nToplam temiz kayıt:", len(prices))
print("Eksik değer:", prices.isna().sum().sum())
print("Tekrar eden kayıt:",
      prices.duplicated(["date", "asset"]).sum())

print("\nAltı varlığın fiyat temizliği tamamlandı.")

# %% Cell 15

# 1. Ekonomik göstergeleri temizle

cpi = clean(
    fred_raw["CPIAUCSL"],
    "observation_date",
    ["CPIAUCSL"],
    positive=["CPIAUCSL"]
)

rate = clean(
    fred_raw["FEDFUNDS"],
    "observation_date",
    ["FEDFUNDS"]
)

dollar = clean(
    fred_raw["DTWEXBGS"],
    "observation_date",
    ["DTWEXBGS"],
    positive=["DTWEXBGS"]
)

# 2. Jeopolitik risk verilerini temizle

# DAY yerine doğrulanmış date sütununu kullan
gprd = clean(
    gpr_daily_raw,
    "date",
    ["GPRD", "GPRD_ACT", "GPRD_THREAT"]
)

gprm = clean(
    gpr_month_raw,
    "month",
    ["GPRH", "GPRHT", "GPRHA", "GPRC_TUR"]
)

# 3. Enflasyon oranlarını hesapla

cpi = cpi.sort_values("date").reset_index(drop=True)

cpi["inflation_monthly"] = (
    cpi["CPIAUCSL"].pct_change(
        fill_method=None
    ) * 100
)

cpi["inflation_yearly"] = (
    cpi["CPIAUCSL"].pct_change(
        periods=12,
        fill_method=None
    ) * 100
)

# 4. Temiz ekonomik veri özeti

macro_sources = {
    "Enflasyon": cpi,
    "FED Faiz": rate,
    "Dolar Endeksi": dollar,
    "GPR Günlük": gprd,
    "GPR Aylık": gprm
}

macro_summary = []

for name, df in macro_sources.items():

    macro_summary.append({
        "Gösterge": name,
        "Kayıt": len(df),
        "Başlangıç": df["date"].min(),
        "Bitiş": df["date"].max(),
        "Eksik Hücre": int(df.isna().sum().sum())
    })

print("EKONOMİK GÖSTERGELER")
display(pd.DataFrame(macro_summary))


# 5. Tahmini yayın gecikmelerini tanımla

# Gerçek yayın tarihleri ve geçmiş revizyonlar
# doğrulanmadığından bunlar varsayımsal gecikmelerdir.

def daily_availability(df, lag_days=7):

    out = df.copy()

    out["available_date"] = (
        out["date"] + pd.Timedelta(days=lag_days)
    )

    return (
        out.drop(columns="date")
        .sort_values("available_date")
    )


def monthly_availability(df, lag_days=30):

    out = df.copy()

    out["available_date"] = (
        out["date"].dt.to_period("M")
        .dt.to_timestamp()
        + pd.offsets.MonthBegin(1)
        + pd.Timedelta(days=lag_days)
    )

    return (
        out.drop(columns="date")
        .sort_values("available_date")
    )


sources = {
    "dollar": daily_availability(dollar, 7),
    "gpr_daily": daily_availability(gprd, 14),
    "cpi": monthly_availability(cpi, 30),
    "fed": monthly_availability(rate, 30),
    "gpr_monthly": monthly_availability(gprm, 30)
}


# 6. Fiyat ve ekonomik verileri birleştir

merged = prices.sort_values("date").copy()

for name, source in sources.items():

    source = source.rename(columns={
        "available_date": f"{name}_available_date"
    })

    availability_col = f"{name}_available_date"

    merged = pd.merge_asof(
        merged.sort_values("date"),
        source.sort_values(availability_col),
        left_on="date",
        right_on=availability_col,
        direction="backward",
        allow_exact_matches=True
    )

    valid = merged[availability_col].notna()

    assert (
        merged.loc[valid, availability_col]
        <= merged.loc[valid, "date"]
    ).all()


merged = (
    merged.sort_values(["date", "asset"])
    .reset_index(drop=True)
)

assert len(merged) == len(prices)
assert not merged.duplicated(["date", "asset"]).any()


# 7. Birleştirme sonuçları

print("\nBİRLEŞTİRİLMİŞ VERİ ÖZETİ")

display(
    pd.DataFrame({
        "Sütun": merged.columns,
        "Eksik Kayıt": merged.isna().sum().values,
        "Eksik Oranı (%)": (
            merged.isna().mean().values * 100
        ).round(2)
    })
)

print("\nVARLIK BAZINDA KAYIT SAYILARI")

display(
    merged.groupby("asset").agg(
        Kayit=("date", "size"),
        Baslangic=("date", "min"),
        Bitis=("date", "max")
    )
)

print("\nBİRLEŞTİRİLMİŞ VERİ ÖRNEĞİ")
display(merged.tail(12))

print("\nToplam kayıt:", len(merged))
print("Toplam sütun:", len(merged.columns))
print("Tekrar eden kayıt:",
      merged.duplicated(["date", "asset"]).sum())

print("\nEkonomik veri birleştirme tamamlandı.")

# %% Cell 16

# 1. Temiz veri dosyalarının yolları

price_path = PROCESSED / "asset_prices_clean.csv"
macro_path = PROCESSED / "asset_macro_asof.csv"

# 2. Temiz verileri kaydet

prices.to_csv(
    price_path,
    index=False,
    date_format="%Y-%m-%d"
)

merged.to_csv(
    macro_path,
    index=False,
    date_format="%Y-%m-%d"
)

# 3. Veri kalitesi özetini kaydet

quality_report = pd.DataFrame(quality)

quality_report.to_csv(
    PROCESSED / "data_cleaning_summary.csv",
    index=False
)

missing_report = pd.DataFrame({
    "column": merged.columns,
    "missing_count": merged.isna().sum().values,
    "missing_percent": (
        merged.isna().mean().values * 100
    ).round(2)
})

missing_report.to_csv(
    PROCESSED / "missing_values_summary.csv",
    index=False
)

# 4. Kaydedilen dosyaları doğrula

saved_prices = pd.read_csv(price_path)
saved_macro = pd.read_csv(macro_path)

assert saved_prices.shape == prices.shape
assert saved_macro.shape == merged.shape

assert not saved_prices.duplicated(
    ["date", "asset"]
).any()

assert not saved_macro.duplicated(
    ["date", "asset"]
).any()

# 5. Oluşturulan dosyaları göster

print("KAYDEDİLEN DOSYALAR\n")

files_summary = []

for path in sorted(PROCESSED.glob("*.csv")):

    files_summary.append({
        "Dosya": path.name,
        "Boyut (MB)": round(
            path.stat().st_size / 1024**2, 3
        ),
        "Durum": "Kaydedildi"
    })

display(pd.DataFrame(files_summary))

print("\nTemiz fiyat verisi:", saved_prices.shape)
print("Birleşik veri:", saved_macro.shape)
print("Varlık sayısı:", saved_prices["asset"].nunique())
print("Kayıt konumu:", PROCESSED)

print("\nVERİ TEMİZLEME VE ÖN İŞLEME TAMAMLANDI.")
