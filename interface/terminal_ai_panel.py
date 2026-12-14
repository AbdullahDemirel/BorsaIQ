# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 78
from pathlib import Path

# ============================================================
# BORSAIQ - HÜCRE 8.3
# Üç sınıflı yapay zekâ tahmin paneli
# ============================================================

assert len(BIQ_PREDICTIONS) == 6

# Orijinal tasarımın yedeğini bellekte sakla

if "BIQ_HTML_BACKUP_83" not in globals():
    BIQ_HTML_BACKUP_83 = BIQ_HTML

if "BIQ_CSS_BACKUP_83" not in globals():
    BIQ_CSS_BACKUP_83 = BIQ_CSS

# ------------------------------------------------------------
# 1. Yeni yapay zekâ paneli
# ------------------------------------------------------------

BIQ_AI_PANEL_V2 = Path(__file__).with_name("terminal_ai_panel.js").read_text(encoding="utf-8")

# ------------------------------------------------------------
# 2. Yeni panelin CSS tasarımı
# ------------------------------------------------------------

BIQ_AI_CSS_V2 = Path(__file__).with_name("terminal_ai_panel.css").read_text(encoding="utf-8")

# ------------------------------------------------------------
# 3. Yalnızca eski AI panelini değiştir
# ------------------------------------------------------------

biq_original_html = BIQ_HTML_BACKUP_83

biq_start_marker = "function aiPanel(a){"
biq_end_marker = "function projectSummary(){"

assert biq_original_html.count(biq_start_marker) == 1
assert biq_original_html.count(biq_end_marker) == 1

biq_panel_start = biq_original_html.index(
    biq_start_marker
)

biq_panel_end = biq_original_html.index(
    biq_end_marker,
    biq_panel_start
)

biq_html_candidate = (
    biq_original_html[:biq_panel_start]
    + BIQ_AI_PANEL_V2
    + "\n\n"
    + biq_original_html[biq_panel_end:]
)

assert biq_html_candidate.count(biq_start_marker) == 1

assert "__BIQ_DATA__" in biq_html_candidate
assert "__BIQ_CSS__" in biq_html_candidate

# Güncellenmiş tasarımı bağla

BIQ_HTML = biq_html_candidate

BIQ_CSS = (
    BIQ_CSS_BACKUP_83
    + "\n"
    + BIQ_AI_CSS_V2
)

# ------------------------------------------------------------
# 4. Veri aktarım kontrolü
# ------------------------------------------------------------

biq_payload_check = biq_build_payload()

for asset in BIQ_ASSETS:

    prediction = biq_payload_check["assets"][asset]["prediction"]

    assert prediction is not None
    assert prediction["label"] in [
        "Yükseliş", "Sabit", "Düşüş"
    ]

    assert "probability_flat" in prediction

print("=" * 65)
print("BORSAIQ - YAPAY ZEKA PANELI GUNCELLEMESI")
print("=" * 65)

print("Bağlanan tahmin: 6/6")
print("Olasılık destekli model: 4/6")
print("Yalnızca yön tahmini: 2/6")
print("Üç sınıflı panel kodu: Hazır")
print("Orijinal tasarım yedeği: Hazır")
print("Yeni model eğitimi: Hayır")
print("Sahte olasılık: Hayır")

print("\nGüncellenmiş finans terminali açılıyor...")

biq_launch_terminal(height=1150)
