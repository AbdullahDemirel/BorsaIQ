# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 29

import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/BorsaIQ")
APRIORI_REPORTS = ROOT / "reports/apriori"
APRIORI_REPORTS.mkdir(parents=True, exist_ok=True)

apriori_data = pd.read_csv(
    ROOT / "data/processed/borsaiq_features.csv",
    parse_dates=["date"]
)

# Yalnızca eğitim verilerini kullan
apriori_train = apriori_data[
    apriori_data["split_1"] == "train"
].copy()

# Teknik göstergelerin kategorilere dönüştürülmesi
apriori_train["RSI"] = pd.cut(
    apriori_train["rsi_14"],
    bins=[-np.inf, 30, 70, np.inf],
    labels=["Dusuk", "Normal", "Yuksek"]
)

apriori_train["Trend"] = np.where(
    apriori_train["sma_distance_20"] > 0,
    "Yukari",
    "Asagi"
)

apriori_train.loc[
    apriori_train["sma_distance_20"].isna(),
    "Trend"
] = np.nan

apriori_train["MACD"] = np.where(
    apriori_train["macd_histogram"] > 0,
    "Pozitif",
    "Negatif"
)

apriori_train.loc[
    apriori_train["macd_histogram"].isna(),
    "MACD"
] = np.nan

apriori_train["Momentum"] = pd.cut(
    apriori_train["return_5"],
    bins=[-np.inf, -1, 1, np.inf],
    labels=["Negatif", "Notr", "Pozitif"]
)

# FED faiz kategorileri
apriori_train["Faiz"] = (
    apriori_train["fed_regime"].map({
        0: "Dusuk",
        1: "Orta",
        2: "Yuksek",
        3: "Cok_Yuksek"
    })
)

# Eğitim verisinden volatilite ve risk eşikleri
thresholds = []

for asset, group in apriori_train.groupby("asset"):

    for source, destination in [
        ("volatility_20", "Volatilite"),
        ("GPRD", "Jeopolitik_Risk"),
        ("inflation_yearly", "Enflasyon")
    ]:

        q1 = group[source].quantile(0.33)
        q2 = group[source].quantile(0.67)

        values = group[source]

        categories = np.select(
            [values <= q1, values <= q2],
            ["Dusuk", "Orta"],
            default="Yuksek"
        )

        categories = pd.Series(
            categories,
            index=group.index
        ).where(values.notna())

        apriori_train.loc[
            group.index, destination
        ] = categories

        thresholds.append({
            "Varlik": asset,
            "Gosterge": source,
            "Alt_Esik": q1,
            "Ust_Esik": q2
        })

# Sonraki fiyat hareketi
apriori_train["Sonuc"] = (
    apriori_train["target_direction_1"].map({
        -1: "Dusus",
        0: "Degismedi",
        1: "Yukselis"
    })
)

# Apriori kategorileri
apriori_columns = [
    "RSI",
    "Trend",
    "MACD",
    "Momentum",
    "Volatilite",
    "Faiz",
    "Enflasyon",
    "Jeopolitik_Risk",
    "Sonuc"
]

# Fiyat odaklı ve deneysel makro veri grupları
apriori_price_columns = [
    "RSI",
    "Trend",
    "MACD",
    "Momentum",
    "Volatilite",
    "Sonuc"
]

apriori_price = apriori_train[
    ["date", "asset"] + apriori_price_columns
].dropna().copy()

apriori_macro = apriori_train[
    ["date", "asset"] + apriori_columns
].dropna().copy()

print("APRIORI VERİ HAZIRLIĞI")
print("Toplam eğitim kaydı:", len(apriori_train))
print("Fiyat odaklı kayıt:", len(apriori_price))
print("Makroekonomik deneysel kayıt:", len(apriori_macro))

print("\nKATEGORİK VERİ ÖRNEĞİ")
display(apriori_macro.head(15))

print("\nKATEGORİ DAĞILIMLARI")

for column in apriori_columns:
    print("\n", column)
    display(apriori_macro[column].value_counts())

print("\nVARLIK BAZINDA KAYIT SAYILARI")
display(pd.concat([
    apriori_price.groupby("asset").size().rename("Fiyat"),
    apriori_macro.groupby("asset").size().rename("Makro")
], axis=1))

pd.DataFrame(thresholds).to_csv(
    APRIORI_REPORTS / "category_thresholds.csv",
    index=False
)

apriori_price.to_csv(
    APRIORI_REPORTS / "transactions_price.csv",
    index=False
)

apriori_macro.to_csv(
    APRIORI_REPORTS / "transactions_macro.csv",
    index=False
)

print("\nApriori veri hazırlığı tamamlandı.")

# %% Cell 30

import pandas as pd
import numpy as np
from itertools import combinations
from collections import Counter
from time import perf_counter

# Apriori parametreleri
MIN_SUPPORT = 0.02
MAX_ITEMSET_LENGTH = 4

# 1. Kategorik verileri işlem kümelerine dönüştür
def create_transactions(data, columns):

    return [
        frozenset(
            f"{column}={value}"
            for column, value in zip(columns, row)
        )
        for row in data[columns].itertuples(
            index=False, name=None
        )
    ]

# 2. Apriori algoritması
def apriori_algorithm(
    transactions,
    min_support=0.02,
    max_length=4
):

    n = len(transactions)

    if n == 0:
        return {}

    min_count = int(np.ceil(min_support * n))

    # Tek elemanlı kümelerin frekansları
    item_counts = Counter()

    for transaction in transactions:
        item_counts.update(transaction)

    current = {
        frozenset([item]): count
        for item, count in item_counts.items()
        if count >= min_count
    }

    frequent_itemsets = current.copy()

    # Hızlı destek hesabı için işlem indeksleri
    item_tidsets = {}

    for tid, transaction in enumerate(transactions):

        for item in transaction:

            item_tidsets.setdefault(
                item, set()
            ).add(tid)

    k = 2

    while current and k <= max_length:

        previous = list(current.keys())
        candidates = set()

        # Aday üretme ve Apriori budama
        for first, second in combinations(previous, 2):

            candidate = first | second

            if len(candidate) != k:
                continue

            # Aynı göstergenin iki kategorisini alma
            attributes = [
                item.split("=", 1)[0]
                for item in candidate
            ]

            if len(set(attributes)) != k:
                continue

            # Tüm alt kümeler sık olmalı
            if all(
                frozenset(subset) in current
                for subset in combinations(candidate, k - 1)
            ):
                candidates.add(candidate)

        next_level = {}

        # Destek sayılarının hesaplanması
        for candidate in candidates:

            tidsets = sorted(
                [item_tidsets[item] for item in candidate],
                key=len
            )

            matched = tidsets[0].copy()

            for tids in tidsets[1:]:
                matched.intersection_update(tids)

                if len(matched) < min_count:
                    break

            count = len(matched)

            if count >= min_count:
                next_level[candidate] = count

        frequent_itemsets.update(next_level)

        current = next_level
        k += 1

    return {
        itemset: count / n
        for itemset, count in frequent_itemsets.items()
    }

# 3. Küçük örnekle algoritmayı doğrula
test_transactions = [
    frozenset(["A", "B"]),
    frozenset(["A", "C"]),
    frozenset(["A", "B", "C"]),
    frozenset(["B", "C"])
]

test_result = apriori_algorithm(
    test_transactions,
    min_support=0.50,
    max_length=3
)

assert np.isclose(
    test_result[frozenset(["A"])], 0.75
)

assert np.isclose(
    test_result[frozenset(["A", "B"])], 0.50
)

assert frozenset(["A", "B", "C"]) not in test_result

print("Apriori algoritma doğrulaması: BAŞARILI")

# 4. Altı varlık için algoritmayı çalıştır
apriori_results = {}
summary_rows = []
itemset_rows = []

datasets = {
    "price": (
        apriori_price,
        apriori_price_columns
    ),
    "macro_experimental": (
        apriori_macro,
        apriori_columns
    )
}

for dataset_name, (data, columns) in datasets.items():

    for asset, group in data.groupby("asset"):

        start = perf_counter()

        transactions = create_transactions(
            group, columns
        )

        frequent = apriori_algorithm(
            transactions,
            min_support=MIN_SUPPORT,
            max_length=MAX_ITEMSET_LENGTH
        )

        apriori_results[
            (dataset_name, asset)
        ] = frequent

        elapsed = perf_counter() - start

        summary_rows.append({
            "Veri Grubu": dataset_name,
            "Varlık": asset,
            "İşlem Sayısı": len(transactions),
            "1 Elemanlı": sum(
                len(s) == 1 for s in frequent
            ),
            "2 Elemanlı": sum(
                len(s) == 2 for s in frequent
            ),
            "3 Elemanlı": sum(
                len(s) == 3 for s in frequent
            ),
            "4 Elemanlı": sum(
                len(s) == 4 for s in frequent
            ),
            "Toplam Sık Küme": len(frequent),
            "Süre (sn)": round(elapsed, 3)
        })

        for itemset, support in frequent.items():

            itemset_rows.append({
                "dataset": dataset_name,
                "asset": asset,
                "itemset": " | ".join(sorted(itemset)),
                "length": len(itemset),
                "support": support
            })

# 5. Sonuçları raporla
apriori_summary = pd.DataFrame(summary_rows)

frequent_itemsets_df = pd.DataFrame(itemset_rows)

print("\nAPRIORI ALGORİTMASI SONUÇLARI")

display(apriori_summary)

print("\nToplam sık öğe kümesi:",
      len(frequent_itemsets_df))

print("\nEN YÜKSEK DESTEKLİ 20 ÇOK ELEMANLI KÜME")

display(
    frequent_itemsets_df[
        frequent_itemsets_df["length"] >= 2
    ].sort_values(
        "support", ascending=False
    ).head(20).round(4)
)

# 6. Sonuçları kaydet
apriori_summary.to_csv(
    APRIORI_REPORTS / "apriori_summary.csv",
    index=False
)

frequent_itemsets_df.to_csv(
    APRIORI_REPORTS / "frequent_itemsets.csv",
    index=False
)

print("\nApriori algoritması tamamlandı.")

# %% Cell 31

import pandas as pd
import numpy as np

# 1. Birliktelik kuralı parametreleri
MIN_CONFIDENCE = 0.55
MIN_LIFT = 1.05

# 2. Birliktelik kurallarını oluştur
def generate_association_rules(
    frequent_itemsets,
    dataset_name,
    asset,
    transaction_count
):

    rules = []

    for itemset, support in frequent_itemsets.items():

        if len(itemset) < 2:
            continue

        # Yalnızca fiyat hareketi sonuç olsun
        outcomes = [
            item for item in itemset
            if item.startswith("Sonuc=")
        ]

        if len(outcomes) != 1:
            continue

        outcome = outcomes[0]

        if outcome not in [
            "Sonuc=Yukselis",
            "Sonuc=Dusus"
        ]:
            continue

        consequent = frozenset([outcome])
        antecedent = itemset - consequent

        antecedent_support = frequent_itemsets.get(
            antecedent, 0
        )

        consequent_support = frequent_itemsets.get(
            consequent, 0
        )

        if antecedent_support == 0:
            continue

        if consequent_support == 0:
            continue

        confidence = support / antecedent_support
        lift = confidence / consequent_support

        leverage = support - (
            antecedent_support * consequent_support
        )

        conviction = (
            (1 - consequent_support) /
            (1 - confidence)
            if confidence < 1
            else np.inf
        )

        rules.append({
            "dataset": dataset_name,
            "asset": asset,
            "antecedent": " | ".join(
                sorted(antecedent)
            ),
            "consequent": outcome,
            "condition_count": len(antecedent),
            "support": support,
            "confidence": confidence,
            "lift": lift,
            "leverage": leverage,
            "conviction": conviction,
            "baseline_probability": consequent_support,
            "probability_gain_pp": (
                confidence - consequent_support
            ) * 100,
            "condition_count_rows": round(
                antecedent_support * transaction_count
            ),
            "matching_count": round(
                support * transaction_count
            )
        })

    return rules

# 3. Tüm varlıkların kurallarını çıkar
all_rules = []

for (dataset_name, asset), frequent in (
    apriori_results.items()
):

    data, columns = datasets[dataset_name]

    transaction_count = len(
        data[data["asset"] == asset]
    )

    rules = generate_association_rules(
        frequent,
        dataset_name,
        asset,
        transaction_count
    )

    all_rules.extend(rules)

rules_df = pd.DataFrame(all_rules)

# 4. Güçlü kural adaylarını filtrele
strong_rules = rules_df[
    (rules_df["support"] >= MIN_SUPPORT) &
    (rules_df["confidence"] >= MIN_CONFIDENCE) &
    (rules_df["lift"] >= MIN_LIFT)
].copy()

strong_rules = strong_rules.sort_values(
    ["lift", "confidence", "support"],
    ascending=False
).reset_index(drop=True)

# 5. Kural dağılımları
print("BİRLİKTELİK KURALLARI ÖZETİ")
print("Toplam kural:", len(rules_df))
print("Güçlü kural adayı:", len(strong_rules))
print("Minimum support:", MIN_SUPPORT)
print("Minimum confidence:", MIN_CONFIDENCE)
print("Minimum lift:", MIN_LIFT)

print("\nVARLIK BAZINDA KURAL SAYILARI")

display(
    strong_rules.groupby(
        ["asset", "dataset", "consequent"]
    ).size().unstack(
        fill_value=0
    )
)

# 6. En güçlü yükseliş kuralları
display_columns = [
    "asset",
    "dataset",
    "antecedent",
    "consequent",
    "support",
    "confidence",
    "lift",
    "baseline_probability",
    "probability_gain_pp",
    "matching_count"
]

print("\nEN GÜÇLÜ 15 YÜKSELİŞ KURALI")

display(
    strong_rules[
        strong_rules["consequent"] ==
        "Sonuc=Yukselis"
    ][display_columns].head(15).round(4)
)

# 7. En güçlü düşüş kuralları
print("\nEN GÜÇLÜ 15 DÜŞÜŞ KURALI")

display(
    strong_rules[
        strong_rules["consequent"] ==
        "Sonuc=Dusus"
    ][display_columns].head(15).round(4)
)

# 8. Her varlığın en güçlü kuralları
print("\nHER VARLIĞIN EN GÜÇLÜ KURALLARI")

best_asset_rules = (
    strong_rules.groupby(
        ["asset", "dataset", "consequent"],
        sort=False
    ).head(1)
)

display(
    best_asset_rules[
        display_columns
    ].round(4)
)

# 9. Matematiksel doğrulamalar
assert rules_df["support"].between(0, 1).all()

assert rules_df["confidence"].between(
    0, 1
).all()

assert (rules_df["lift"] > 0).all()

assert np.allclose(
    rules_df["lift"],
    rules_df["confidence"] /
    rules_df["baseline_probability"]
)

print("\nKural hesaplama kontrolleri: BAŞARILI")

# 10. Sonuçları kaydet
rules_df.to_csv(
    APRIORI_REPORTS / "all_rules.csv",
    index=False
)

strong_rules.to_csv(
    APRIORI_REPORTS / "strong_rules.csv",
    index=False
)

best_asset_rules.to_csv(
    APRIORI_REPORTS / "best_asset_rules.csv",
    index=False
)

print("\nBirliktelik kuralları oluşturuldu.")

# %% Cell 32

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Doğrulama verisini hazırla
apriori_val = apriori_data[
    apriori_data["split_1"] == "validation"
].copy()

apriori_val["RSI"] = pd.cut(
    apriori_val["rsi_14"],
    bins=[-np.inf, 30, 70, np.inf],
    labels=["Dusuk", "Normal", "Yuksek"]
)

apriori_val["Trend"] = np.where(
    apriori_val["sma_distance_20"] > 0,
    "Yukari",
    "Asagi"
)

apriori_val.loc[
    apriori_val["sma_distance_20"].isna(),
    "Trend"
] = np.nan

apriori_val["MACD"] = np.where(
    apriori_val["macd_histogram"] > 0,
    "Pozitif",
    "Negatif"
)

apriori_val.loc[
    apriori_val["macd_histogram"].isna(),
    "MACD"
] = np.nan

apriori_val["Momentum"] = pd.cut(
    apriori_val["return_5"],
    bins=[-np.inf, -1, 1, np.inf],
    labels=["Negatif", "Notr", "Pozitif"]
)

apriori_val["Faiz"] = apriori_val[
    "fed_regime"
].map({
    0: "Dusuk",
    1: "Orta",
    2: "Yuksek",
    3: "Cok_Yuksek"
})

# 2. Eğitimde öğrenilen eşikleri kullan
threshold_df = pd.DataFrame(thresholds)

category_mapping = {
    "volatility_20": "Volatilite",
    "GPRD": "Jeopolitik_Risk",
    "inflation_yearly": "Enflasyon"
}

for _, row in threshold_df.iterrows():

    asset = row["Varlik"]
    source = row["Gosterge"]
    destination = category_mapping[source]

    mask = apriori_val["asset"] == asset
    values = apriori_val.loc[mask, source]

    categories = np.select(
        [
            values <= row["Alt_Esik"],
            values <= row["Ust_Esik"]
        ],
        ["Dusuk", "Orta"],
        default="Yuksek"
    )

    apriori_val.loc[
        mask, destination
    ] = pd.Series(
        categories,
        index=values.index
    ).where(values.notna())

apriori_val["Sonuc"] = apriori_val[
    "target_direction_1"
].map({
    -1: "Dusus",
    0: "Degismedi",
    1: "Yukselis"
})

# 3. Doğrulama veri grupları
validation_datasets = {
    "price": apriori_val[
        ["date", "asset"] +
        apriori_price_columns
    ].dropna(),

    "macro_experimental": apriori_val[
        ["date", "asset"] +
        apriori_columns
    ].dropna()
}

# 4. Eğitim kurallarını doğrula
validation_results = []

for _, rule in strong_rules.iterrows():

    data = validation_datasets[
        rule["dataset"]
    ]

    data = data[
        data["asset"] == rule["asset"]
    ]

    conditions = rule["antecedent"].split(" | ")

    mask = pd.Series(True, index=data.index)

    for condition in conditions:

        column, value = condition.split("=", 1)

        mask &= data[column] == value

    outcome = rule["consequent"].split("=", 1)[1]

    outcome_mask = data["Sonuc"] == outcome

    condition_count = int(mask.sum())
    matching_count = int(
        (mask & outcome_mask).sum()
    )

    total = len(data)

    baseline = (
        outcome_mask.mean()
        if total > 0 else np.nan
    )

    support = (
        matching_count / total
        if total > 0 else np.nan
    )

    confidence = (
        matching_count / condition_count
        if condition_count > 0 else np.nan
    )

    lift = (
        confidence / baseline
        if baseline > 0 else np.nan
    )

    result = rule.to_dict()

    result.update({
        "validation_total": total,
        "validation_condition_count": condition_count,
        "validation_matching_count": matching_count,
        "validation_support": support,
        "validation_confidence": confidence,
        "validation_lift": lift,
        "validation_baseline": baseline,
        "confidence_change_pp": (
            confidence - rule["confidence"]
        ) * 100
    })

    validation_results.append(result)

validation_rules = pd.DataFrame(
    validation_results
)

# 5. Doğrulama kriterleri
MIN_VALIDATION_MATCHES = 30

validation_rules["validated"] = (
    (
        validation_rules[
            "validation_condition_count"
        ] >= MIN_VALIDATION_MATCHES
    ) &
    (
        validation_rules[
            "validation_support"
        ] >= MIN_SUPPORT
    ) &
    (
        validation_rules[
            "validation_confidence"
        ] >= MIN_CONFIDENCE
    ) &
    (
        validation_rules[
            "validation_lift"
        ] >= MIN_LIFT
    )
)

validated_rules = validation_rules[
    validation_rules["validated"]
].copy()

validated_rules = validated_rules.sort_values(
    [
        "validation_lift",
        "validation_confidence",
        "validation_support"
    ],
    ascending=False
)

# 6. Genel sonuçlar
print("APRIORI DOĞRULAMA SONUÇLARI")

print("Eğitimde bulunan güçlü kural:",
      len(strong_rules))

print("Doğrulamayı geçen kural:",
      len(validated_rules))

print("Doğrulamayı geçemeyen kural:",
      len(strong_rules) - len(validated_rules))

print(
    "Doğrulama başarı oranı (%):",
    round(
        len(validated_rules) /
        len(strong_rules) * 100, 2
    )
)

print("\nVERİ GRUBU BAZINDA SONUÇLAR")

display(
    validation_rules.groupby("dataset").agg(
        Aday_Kural=("validated", "size"),
        Dogrulanan=("validated", "sum")
    )
)

print("\nVARLIK BAZINDA SONUÇLAR")

display(
    validation_rules.groupby(
        ["asset", "dataset"]
    ).agg(
        Aday_Kural=("validated", "size"),
        Dogrulanan=("validated", "sum")
    )
)

# 7. En güçlü doğrulanan kurallar
result_columns = [
    "asset",
    "dataset",
    "antecedent",
    "consequent",
    "confidence",
    "validation_confidence",
    "lift",
    "validation_lift",
    "validation_condition_count"
]

print("\nEN GÜÇLÜ 20 DOĞRULANAN KURAL")

with pd.option_context(
    "display.max_colwidth", None
):
    display(
        validated_rules[
            result_columns
        ].head(20).round(4)
    )

# 8. Varlık bazında görselleştirme
plot_data = validation_rules.groupby(
    "asset"
).agg(
    Aday=("validated", "size"),
    Dogrulanan=("validated", "sum")
)

plot_data.plot(
    kind="bar",
    figsize=(12, 5)
)

plt.title("Apriori - Aday ve Doğrulanan Kurallar")
plt.xlabel("Varlık")
plt.ylabel("Kural Sayısı")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    APRIORI_REPORTS / "rule_validation.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# 9. Eğitim ve doğrulama confidence karşılaştırması
plt.figure(figsize=(9, 6))

for dataset_name, group in (
    validation_rules.groupby("dataset")
):

    plt.scatter(
        group["confidence"],
        group["validation_confidence"],
        alpha=0.45,
        label=dataset_name
    )

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray"
)

plt.xlabel("Eğitim Confidence")
plt.ylabel("Doğrulama Confidence")
plt.title("Apriori - Kural Tutarlılığı")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    APRIORI_REPORTS / "confidence_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# 10. Sonuçları kaydet
validation_rules.to_csv(
    APRIORI_REPORTS / "rule_validation.csv",
    index=False
)

validated_rules.to_csv(
    APRIORI_REPORTS / "validated_rules.csv",
    index=False
)

assert len(validation_rules) == len(strong_rules)

assert (
    validated_rules[
        "validation_condition_count"
    ] >= MIN_VALIDATION_MATCHES
).all()

print("\nDoğrulama kontrolleri: BAŞARILI")
print("Rapor klasörü:", APRIORI_REPORTS)
print("\nAPRIORI AŞAMASI TAMAMLANDI.")
