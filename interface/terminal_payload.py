# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 69
import json
import html
import numpy as np
import pandas as pd

from IPython.display import HTML, display


# ============================================================
# BORSAIQ | FINANCIAL TERMINAL
# Veri bağlantı katmanı
# ============================================================

BIQ_ASSETS = {
    "gold": {
        "name": "Altın",
        "symbol": "GC=F",
        "short": "ALTIN",
        "currency": "USD",
        "category": "Değerli Metal",
        "precision": 2,
        "icon": "Au"
    },
    "silver": {
        "name": "Gümüş",
        "symbol": "SI=F",
        "short": "GÜMÜŞ",
        "currency": "USD",
        "category": "Değerli Metal",
        "precision": 3,
        "icon": "Ag"
    },
    "brent": {
        "name": "Brent Petrol",
        "symbol": "BZ=F",
        "short": "BRENT",
        "currency": "USD",
        "category": "Enerji",
        "precision": 2,
        "icon": "Br"
    },
    "wti": {
        "name": "WTI Petrol",
        "symbol": "CL=F",
        "short": "WTI",
        "currency": "USD",
        "category": "Enerji",
        "precision": 2,
        "icon": "WT"
    },
    "usd_try": {
        "name": "Amerikan Doları",
        "symbol": "USD/TRY",
        "short": "USD/TRY",
        "currency": "TRY",
        "category": "Döviz",
        "precision": 4,
        "icon": "$"
    },
    "eur_try": {
        "name": "Euro",
        "symbol": "EUR/TRY",
        "short": "EUR/TRY",
        "currency": "TRY",
        "category": "Döviz",
        "precision": 4,
        "icon": "€"
    }
}


# ------------------------------------------------------------
# GERÇEK VERİ BAĞLANTILARI
# Daha sonra mevcut DataFrame ve modeller buraya bağlanacak.
# ------------------------------------------------------------

BIQ_PRICE_DATA = None
BIQ_MODEL_RESULTS = {}
BIQ_PREDICTIONS = {}
BIQ_ANALYSIS = {}


def biq_get_price_data(asset):
    """
    Girdi:
        asset: gold, silver, brent, wti, usd_try, eur_try

    Beklenen DataFrame:
        date, asset, close

    İsteğe bağlı:
        open, high, low, volume

    'value' sütunu da kapanış değeri olarak desteklenir.
    """

    if BIQ_PRICE_DATA is None:
        return pd.DataFrame()

    df = BIQ_PRICE_DATA.copy()

    if "asset" not in df.columns:
        raise ValueError("Veri setinde asset sütunu bulunamadı.")

    df = df[df["asset"] == asset].copy()

    if "close" not in df.columns and "value" in df.columns:
        df = df.rename(columns={"value": "close"})

    if df.empty:
        return pd.DataFrame()

    required = {"date", "close"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Eksik sütunlar: {required - set(df.columns)}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    ).dt.normalize()

    for column in ["open", "high", "low", "close", "volume"]:

        if column not in df.columns:
            df[column] = np.nan

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["date", "close"])
    df = df.sort_values("date")

    if df["date"].duplicated().any():
        raise ValueError(
            f"{asset} için tekrar eden tarih bulundu."
        )

    # Tutarsız OHLC kayıtlarını mum olarak gösterme.
    valid_ohlc = (
        df[["open", "high", "low", "close"]]
        .notna().all(axis=1)
        & (df["high"] >= df[["open", "close"]].max(axis=1))
        & (df["low"] <= df[["open", "close"]].min(axis=1))
        & (df["high"] >= df["low"])
    )

    df.loc[
        ~valid_ohlc,
        ["open", "high", "low"]
    ] = np.nan

    df.loc[df["volume"] < 0, "volume"] = np.nan

    return df.reset_index(drop=True)


def biq_technical_indicators(df):
    """
    Teknik göstergeleri gerçek kapanış verilerinden hesaplar.
    """

    if df.empty:
        return df.copy()

    df = df.copy()
    close = df["close"].astype(float)

    # Basit hareketli ortalamalar
    for period in (20, 50, 200):
        df[f"sma{period}"] = close.rolling(
            period,
            min_periods=period
        ).mean()

    # Bollinger bantları
    std20 = close.rolling(
        20,
        min_periods=20
    ).std(ddof=0)

    df["bb_upper"] = df["sma20"] + 2 * std20
    df["bb_lower"] = df["sma20"] - 2 * std20

    # MACD 12,26,9
    ema12 = close.ewm(
        span=12,
        adjust=False,
        min_periods=12
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False,
        min_periods=26
    ).mean()

    df["macd"] = ema12 - ema26

    df["signal"] = df["macd"].ewm(
        span=9,
        adjust=False,
        min_periods=9
    ).mean()

    df["histogram"] = df["macd"] - df["signal"]

    # RSI 14 - Wilder yöntemi
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    def wilder_average(series, period=14):

        result = pd.Series(
            np.nan,
            index=series.index,
            dtype=float
        )

        if len(series) <= period:
            return result

        result.iloc[period] = series.iloc[
            1:period + 1
        ].mean()

        for i in range(period + 1, len(series)):

            result.iloc[i] = (
                result.iloc[i - 1] * (period - 1)
                + series.iloc[i]
            ) / period

        return result

    avg_gain = wilder_average(gain)
    avg_loss = wilder_average(loss)

    rs = avg_gain / avg_loss

    df["rsi"] = 100 - 100 / (1 + rs)

    df.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "rsi"
    ] = 100

    df.loc[
        (avg_loss == 0) & (avg_gain == 0),
        "rsi"
    ] = 50

    return df


def biq_get_model_result(asset):
    """
    Beklenen alanlar:
        model_name
        accuracy
        balanced_accuracy
        macro_f1
        test_size
        evaluated_at
    """
    return BIQ_MODEL_RESULTS.get(asset)


def biq_get_prediction(asset):
    """
    Beklenen alanlar:
        label
        probability_up
        probability_down
        as_of
        horizon
    """
    return BIQ_PREDICTIONS.get(asset)


def biq_get_analysis(section):
    """
    Ekonomik analiz, GPR, Apriori ve kümeleme bağlantısı.

    Beklenen yapı:
        {
            "columns": [...],
            "rows": [...]
        }
    """
    return BIQ_ANALYSIS.get(section)


def biq_json_safe(value):

    if isinstance(value, dict):
        return {
            str(k): biq_json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple, np.ndarray)):
        return [biq_json_safe(v) for v in value]

    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()

    if isinstance(value, np.generic):
        return biq_json_safe(value.item())

    if value is None or value is pd.NA:
        return None

    if isinstance(value, float) and not np.isfinite(value):
        return None

    return value


def biq_build_payload():

    payload = {
        "assets": {},
        "analysis": {},
        "summary": {
            "asset_count": 6,
            "record_count": 35667,
            "algorithm_count": 8,
            "evaluated_models": 48,
            "final_models": 6
        }
    }

    columns = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "sma20",
        "sma50",
        "sma200",
        "bb_upper",
        "bb_lower",
        "macd",
        "signal",
        "histogram",
        "rsi"
    ]

    for asset, metadata in BIQ_ASSETS.items():

        df = biq_get_price_data(asset)
        df = biq_technical_indicators(df)

        records = []

        if not df.empty:

            df = df.copy()

            df["date"] = df["date"].dt.strftime(
                "%Y-%m-%d"
            )

            records = json.loads(
                df[columns].to_json(
                    orient="values",
                    double_precision=10
                )
            )

        payload["assets"][asset] = {
            **metadata,
            "columns": columns,
            "records": records,
            "model": biq_get_model_result(asset),
            "prediction": biq_get_prediction(asset)
        }

    for section in [
        "economy",
        "geopolitics",
        "apriori",
        "clustering",
        "laboratory"
    ]:
        payload["analysis"][section] = biq_get_analysis(
            section
        )

    return biq_json_safe(payload)


print("BorsaIQ veri bağlantı katmanı hazır.")
