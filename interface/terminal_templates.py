# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 70
from pathlib import Path

BIQ_CSS = Path(__file__).with_name("terminal.css").read_text(encoding="utf-8")

# %% Cell 71
from pathlib import Path

BIQ_HTML = Path(__file__).with_name("terminal.html.in").read_text(encoding="utf-8").replace(
    "__BIQ_SCRIPT__",
    Path(__file__).with_name("terminal.js").read_text(encoding="utf-8"),
)
