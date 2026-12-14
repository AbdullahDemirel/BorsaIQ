# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 82
from pathlib import Path

# ============================================================
# BORSAIQ — HÜCRE 9.1
# PREMIUM FINANCIAL TERMINAL UPGRADE
# ============================================================
# Mevcut HTML, CSS, JavaScript ve veri bağlantıları korunur.
# Dosya yazılmaz. Paket kurulmaz. Model eğitilmez.
# ============================================================

import json
import re
import math
import html
import numpy as np
import pandas as pd

from IPython.display import HTML, display


# ============================================================
# 1. MEVCUT SİSTEM KONTROLÜ
# ============================================================

_biq91_required = [
    "BIQ_HTML",
    "BIQ_CSS",
    "BIQ_ASSETS",
    "BIQ_PRICE_DATA",
    "BIQ_MODEL_RESULTS",
    "BIQ_PREDICTIONS",
    "BIQ_ANALYSIS",
    "biq_build_payload",
    "biq_launch_terminal"
]

_biq91_missing = [
    name for name in _biq91_required
    if name not in globals()
]

if _biq91_missing:
    raise RuntimeError(
        "Önce mevcut BorsaIQ arayüz hücrelerini çalıştırın. "
        f"Eksik değişkenler: {_biq91_missing}"
    )

if not isinstance(BIQ_HTML, str):
    raise TypeError("BIQ_HTML metin olmalıdır.")

if not isinstance(BIQ_CSS, str):
    raise TypeError("BIQ_CSS metin olmalıdır.")


# ============================================================
# 2. BELLEK İÇİ YEDEKLEME
# ============================================================

if "BIQ_HTML_BACKUP_91" not in globals():
    BIQ_HTML_BACKUP_91 = BIQ_HTML

if "BIQ_CSS_BACKUP_91" not in globals():
    BIQ_CSS_BACKUP_91 = BIQ_CSS

if "BIQ_BUILD_PAYLOAD_BACKUP_91" not in globals():
    BIQ_BUILD_PAYLOAD_BACKUP_91 = biq_build_payload

if "BIQ_LAUNCH_BACKUP_91" not in globals():
    BIQ_LAUNCH_BACKUP_91 = biq_launch_terminal


# Rapor bağlantıları sonraki entegrasyon hücresinde doldurulabilir.
# Tekrar çalıştırıldığında mevcut bağlantılar sıfırlanmaz.

if "BIQ_REPORTS_91" not in globals():
    BIQ_REPORTS_91 = {}

if "BIQ91_FINAL_METRICS_CONFIRMED" not in globals():
    BIQ91_FINAL_METRICS_CONFIRMED = False


# ============================================================
# 3. GÜVENLİ RAPOR DÖNÜŞTÜRÜCÜLERİ
# ============================================================

def biq91_safe(value):

    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, dict):
        return {
            str(k): biq91_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, pd.DataFrame):
        return biq91_table(value)

    if isinstance(value, pd.Series):
        return biq91_safe(value.to_list())

    if isinstance(value, (list, tuple, np.ndarray)):
        return [biq91_safe(v) for v in value]

    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()

    if isinstance(value, np.generic):
        return biq91_safe(value.item())

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, (str, int, bool)):
        return value

    return str(value)


def biq91_table(source):

    if source is None:
        return None

    if isinstance(source, pd.DataFrame):

        if source.columns.duplicated().any():
            raise ValueError(
                "Raporda tekrar eden sütun isimleri bulundu."
            )

        return {
            "columns": [str(c) for c in source.columns],
            "rows": biq91_safe(
                source.to_dict(orient="records")
            )
        }

    if isinstance(source, list):

        if not source:
            return {"columns": [], "rows": []}

        if not all(isinstance(r, dict) for r in source):
            raise TypeError(
                "Liste biçimindeki raporlar sözlüklerden oluşmalıdır."
            )

        columns = list(dict.fromkeys(
            str(k)
            for row in source
            for k in row.keys()
        ))

        return {
            "columns": columns,
            "rows": biq91_safe(source)
        }

    if isinstance(source, dict):

        if "columns" not in source or "rows" not in source:
            raise ValueError(
                "Rapor columns ve rows alanlarını içermelidir."
            )

        columns = [str(c) for c in source["columns"]]

        if len(columns) != len(set(columns)):
            raise ValueError(
                "Rapor sütunları benzersiz olmalıdır."
            )

        result = []

        for row in source["rows"]:

            if isinstance(row, dict):
                result.append(biq91_safe(row))

            elif isinstance(row, (list, tuple, np.ndarray)):

                if len(row) != len(columns):
                    raise ValueError(
                        "Rapor satırı ile sütun sayısı uyuşmuyor."
                    )

                result.append(
                    biq91_safe(dict(zip(columns, row)))
                )

            else:
                raise TypeError("Geçersiz rapor satırı.")

        return {
            "columns": columns,
            "rows": result
        }

    raise TypeError(
        f"Desteklenmeyen rapor türü: {type(source).__name__}"
    )


# ============================================================
# 4. RAPOR KAYIT SİSTEMİ
# ============================================================

BIQ91_REPORT_NAMES = [

    "economic_correlation",
    "fed_regime_analysis",

    "gpr_correlation",
    "gpr_risk_analysis",

    "gpr_correlation_daily",
    "gpr_correlation_monthly",

    "gpr_risk_daily",
    "gpr_risk_monthly",

    "all_rules",
    "apriori_summary",
    "best_asset_rules",
    "category_thresholds",
    "frequent_itemsets",
    "rule_validation",
    "strong_rules",
    "validated_rules",

    "algorithm_comparison",
    "cluster_sizes",
    "cluster_profiles",
    "cluster_centers",

    "model_validation",
    "model_final_test",
    "model_baseline"
]


def biq91_collect_reports(payload):

    reports = {}
    warnings = []

    analysis = globals().get("BIQ_ANALYSIS", {})

    if not isinstance(analysis, dict):
        analysis = {}

    embedded = payload.get("analysis", {})

    if not isinstance(embedded, dict):
        embedded = {}

    existing_reports = payload.get("reports", {})

    if not isinstance(existing_reports, dict):
        existing_reports = {}

    sources = [
        BIQ_REPORTS_91,
        existing_reports,
        analysis,
        embedded
    ]

    for name in BIQ91_REPORT_NAMES:

        source = None

        for collection in sources:

            if not isinstance(collection, dict):
                continue

            for key in [name, name + ".csv"]:

                if key in collection:
                    source = collection[key]
                    break

            if source is not None:
                break

        if source is None:
            continue

        try:
            reports[name] = biq91_table(source)

        except Exception as exc:

            warnings.append(
                f"{name}: {str(exc)}"
            )

    # Mevcut tek raporlu ekonomik analiz bağlantısını koru.
    # Yalnızca açıkça bilinen sütun yapısı kabul edilir.

    economic = embedded.get("economy")

    if (
        "economic_correlation" not in reports
        and isinstance(economic, dict)
        and "columns" in economic
        and "rows" in economic
    ):

        required_columns = {
            "Varlık",
            "Gösterge",
            "Pearson",
            "Spearman",
            "Kayıt Sayısı"
        }

        if required_columns.issubset(
            set(economic["columns"])
        ):

            try:
                reports["economic_correlation"] = (
                    biq91_table(economic)
                )

            except Exception as exc:
                warnings.append(str(exc))

    return reports, warnings


# ============================================================
# 5. PAYLOAD GENİŞLETME
# ============================================================

def biq91_build_payload():

    original = BIQ_BUILD_PAYLOAD_BACKUP_91()

    if not isinstance(original, dict):
        raise TypeError(
            "Mevcut biq_build_payload() sözlük döndürmelidir."
        )

    payload = dict(original)

    reports, warnings = biq91_collect_reports(payload)

    payload["premium91"] = {
        "version": "9.1",
        "reports": reports,
        "warnings": warnings,
        "final_metrics_confirmed": bool(
            BIQ91_FINAL_METRICS_CONFIRMED
        )
    }

    payload = biq91_safe(payload)

    json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False
    )

    return payload


# ============================================================
# 6. PREMIUM CSS GÜNCELLEMESİ
# ============================================================

BIQ91_CSS_EXTENSION = Path(__file__).with_name("terminal_premium.css").read_text(encoding="utf-8")


# ============================================================
# 7. PREMIUM JAVASCRIPT ANALİZ MOTORU
# ============================================================

BIQ91_JS = Path(__file__).with_name("terminal_premium.js").read_text(encoding="utf-8")


# ============================================================
# 8. MEVCUT GRAFİK MOTORUNU GÜVENLİ ŞEKİLDE GELİŞTİR
# ============================================================

def biq91_patch_chart(source):

    """
    Önceki FinancialChart sınıfındaki panel yüksekliklerini
    günceller.

    Uyumlu yapı bulunamazsa mevcut grafiğe müdahale etmez.
    """

    start = source.find("class FinancialChart")

    if start < 0:
        return source, False

    end = source.find("function chartPanel(", start)

    if end < 0:
        return source, False

    chart_source = source[start:end]

    layout_pattern = re.compile(
        r"const\s+priceTop\s*=\s*20\s*;"
        r".*?"
        r"const\s+rsiBottom\s*=\s*H\s*;",
        re.DOTALL
    )

    if len(layout_pattern.findall(chart_source)) != 1:
        return source, False

    replacement = r"""
        const qHasVolume = this.rows.some(
            r=>finite(r.volume) && r.volume>=0
        );

        const priceTop=20;

        const priceBottom=qHasVolume
            ?H*.56
            :H*.67;

        const volTop=qHasVolume
            ?priceBottom+22
            :priceBottom;

        const volBottom=qHasVolume
            ?H*.69
            :priceBottom;

        const macdTop=volBottom+23;

        const macdBottom=H*.845;

        const rsiTop=macdBottom+22;

        const rsiBottom=H;
    """

    patched = layout_pattern.sub(
        lambda _: replacement,
        chart_source,
        count=1
    )

    volume_title = re.compile(
        r'this\.text\(\s*"HACİM"\s*,'
        r'\s*10\s*,\s*priceBottom\s*\+\s*12\s*,'
        r'\s*C\.muted\s*,\s*10\s*\)\s*;'
    )

    patched, title_count = volume_title.subn(
        lambda m: "if(qHasVolume) " + m.group(0),
        patched,
        count=1
    )

    volume_section = re.compile(
        r"(const\s+volumes\s*=\s*rows\.map"
        r"\(\s*r\s*=>\s*r\.volume\s*\)"
        r"\.filter\(\s*finite\s*\)\s*;)"
        r"(.*?)"
        r"(?=//\s*MACD)",
        re.DOTALL
    )

    patched, section_count = volume_section.subn(
        lambda m: (
            "if(qHasVolume){\n"
            + m.group(1)
            + m.group(2)
            + "\n}\n"
        ),
        patched,
        count=1
    )

    volume_value = re.compile(
        r'this\.text\(\s*'
        r'format\(\s*selected\.volume\s*,\s*0\s*\)\s*,'
        r'\s*67\s*,\s*priceBottom\s*\+\s*12\s*,'
        r'\s*C\.text\s*\)\s*;'
    )

    patched, value_count = volume_value.subn(
        lambda m: "if(qHasVolume) " + m.group(0),
        patched,
        count=1
    )

    empty_volume = re.compile(
        r'this\.text\(\s*"Hacim verisi yok"\s*,'
        r'.*?\)\s*;',
        re.DOTALL
    )

    patched, empty_count = empty_volume.subn(
        lambda m: "if(qHasVolume) " + m.group(0),
        patched,
        count=1
    )

    if not (
        title_count == 1
        and section_count == 1
        and value_count == 1
        and empty_count == 1
    ):
        return source, False

    result = source[:start] + patched + source[end:]

    return result, True


# ============================================================
# 9. GERİ YÜKLEME FONKSİYONU
# ============================================================

def biq91_restore():

    global BIQ_HTML
    global BIQ_CSS
    global biq_build_payload
    global biq_launch_terminal

    BIQ_HTML = BIQ_HTML_BACKUP_91
    BIQ_CSS = BIQ_CSS_BACKUP_91

    biq_build_payload = BIQ_BUILD_PAYLOAD_BACKUP_91
    biq_launch_terminal = BIQ_LAUNCH_BACKUP_91

    print("BorsaIQ önceki arayüzüne geri döndürüldü.")


# ============================================================
# 10. GÜNCELLEMEYİ TEK SEFERDE UYGULA
# ============================================================

def biq91_apply():

    global BIQ_HTML
    global BIQ_CSS
    global biq_build_payload

    original_html = BIQ_HTML_BACKUP_91
    original_css = BIQ_CSS_BACKUP_91

    required_markers = [
        "__BIQ_CSS__",
        "__BIQ_DATA__"
    ]

    missing_markers = [
        marker for marker in required_markers
        if marker not in original_html
    ]

    if missing_markers:

        raise RuntimeError(
            "HTML yer tutucuları bulunamadı. "
            "Mevcut şablon değiştirilmedi. "
            f"Eksik alanlar: {missing_markers}"
        )

    expected_structure = [
        "function render(",
        "function renderNav(",
        "function renderTicker(",
        "function bindAssetButtons(",
        "function renderWatchlist(",
        "function technicalPanel(",
        "function performancePanel("
    ]

    structure_missing = [
        item for item in expected_structure
        if item not in original_html
    ]

    if structure_missing:

        raise RuntimeError(
            "Mevcut HTML yapısı önceki terminal sürümünden "
            "farklı. Güvenlik amacıyla güncelleme uygulanmadı. "
            f"Bulunamayan fonksiyonlar: {structure_missing}"
        )

    candidate_html, volume_patch = biq91_patch_chart(
        original_html
    )

    # Güncelleme mevcut JavaScript ile aynı script kapsamına eklenir.

    script_blocks = list(
        re.finditer(
            r"<script\b[^>]*>(.*?)</script\s*>",
            candidate_html,
            flags=re.DOTALL | re.IGNORECASE
        )
    )

    applicable = [
        block for block in script_blocks
        if "function render(" in block.group(1)
        and "function renderNav(" in block.group(1)
    ]

    if len(applicable) != 1:

        raise RuntimeError(
            "Ana JavaScript bloğu benzersiz şekilde "
            "tespit edilemedi. Mevcut arayüz korunuyor."
        )

    target = applicable[0]

    insertion_point = target.end(1)

    candidate_html = (
        candidate_html[:insertion_point]
        + "\n\n"
        + BIQ91_JS
        + "\n\n"
        + candidate_html[insertion_point:]
    )

    candidate_css = (
        original_css
        + "\n\n"
        + BIQ91_CSS_EXTENSION
    )

    for marker in required_markers:

        if candidate_html.count(marker) != original_html.count(marker):

            raise RuntimeError(
                f"Yer tutucu bütünlüğü bozuldu: {marker}"
            )

    if candidate_html.count(
        "BORSAIQ PREMIUM TERMINAL 9.1"
    ) != 1:

        raise RuntimeError(
            "JavaScript güncellemesi birden fazla kez eklendi."
        )

    if candidate_css.count(
        "BORSAIQ PREMIUM TERMINAL 9.1"
    ) != 1:

        raise RuntimeError(
            "CSS güncellemesi birden fazla kez eklendi."
        )

    # Yalnızca bütün kontroller geçerse değişkenleri güncelle.

    BIQ_HTML = candidate_html
    BIQ_CSS = candidate_css

    biq_build_payload = biq91_build_payload

    print("=" * 58)
    print("BORSAIQ | PREMIUM TERMINAL 9.1")
    print("=" * 58)

    print("✓ HTML yedeği korundu.")
    print("✓ CSS yedeği korundu.")
    print("✓ Orijinal payload fonksiyonu korundu.")
    print("✓ Mevcut veri bağlantıları kullanılmaya devam ediyor.")
    print("✓ Premium CSS ve JavaScript güncellemesi uygulandı.")
    print("✓ Tekrarlı ekleme kontrolü geçti.")
    print("✓ HTML yer tutucuları korundu.")

    if volume_patch:

        print("✓ Dinamik hacim paneli güncellemesi uygulandı.")

    else:

        print(
            "• Grafik motorunun mevcut yapısı farklı. "
            "Orijinal grafik korunuyor. "
            "Dinamik hacim gizleme uygulanmadı."
        )

    print("-" * 58)

    print(
        "Bellekte tanımlı ek rapor sayısı:",
        len(BIQ_REPORTS_91)
    )

    print(
        "Nihai test metrikleri onayı:",
        BIQ91_FINAL_METRICS_CONFIRMED
    )

    print("=" * 58)


# ============================================================
# 11. UYGULA VE MEVCUT BAŞLATICIYLA GÖSTER
# ============================================================

biq91_apply()

biq_launch_terminal()
