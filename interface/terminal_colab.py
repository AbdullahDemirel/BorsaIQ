# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 72
def biq_launch_terminal(height=1150):

    payload = biq_build_payload()

    payload_json = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":")
    )

    # HTML / JavaScript içerisine güvenli veri yerleştirme
    payload_json = (
        payload_json
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )

    document = (
        BIQ_HTML
        .replace("__BIQ_CSS__", BIQ_CSS)
        .replace("__BIQ_DATA__", payload_json)
    )

    iframe = f"""
    <iframe
        srcdoc="{html.escape(document, quote=True)}"
        sandbox="allow-scripts"
        title="BorsaIQ Finans Terminali"
        style="
            display:block;
            width:100%;
            height:{int(height)}px;
            border:1px solid #1c2636;
            border-radius:10px;
            background:#060910;
            color-scheme:dark;
        "
    ></iframe>
    """

    display(HTML(iframe))


# Terminali başlat
biq_launch_terminal()

# %% Cell 79
biq_launch_terminal(height=1150)

# %% Cell 80
from google.colab import output
from pathlib import Path
import json
import threading
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial

biq_web_dir = Path("/content/borsaiq_web")
biq_web_dir.mkdir(exist_ok=True)

payload_json = json.dumps(
    biq_build_payload(),
    ensure_ascii=False,
    allow_nan=False
).replace("<", "\\u003c")

document = (
    BIQ_HTML
    .replace("__BIQ_CSS__", BIQ_CSS)
    .replace("__BIQ_DATA__", payload_json)
)

(biq_web_dir / "index.html").write_text(
    document,
    encoding="utf-8"
)

if "biq_web_server" in globals():
    biq_web_server.shutdown()
    biq_web_server.server_close()

handler = partial(
    SimpleHTTPRequestHandler,
    directory=str(biq_web_dir)
)

biq_web_server = ThreadingHTTPServer(
    ("127.0.0.1", 7865),
    handler
)

threading.Thread(
    target=biq_web_server.serve_forever,
    daemon=True
).start()

output.serve_kernel_port_as_window(7865)

# %% Cell 81
from google.colab.output import eval_js

biq_url = eval_js(
    "google.colab.kernel.proxyPort(7865)"
)

print("BorsaIQ Finans Terminali:")
print(biq_url)

# %% Cell 83
from google.colab.output import eval_js
from pathlib import Path
from IPython.display import HTML, display
import json
import html
import time

biq_web_dir = Path("/content/borsaiq_web")
biq_web_dir.mkdir(exist_ok=True)

payload_json = json.dumps(
    biq_build_payload(),
    ensure_ascii=False,
    allow_nan=False
)

payload_json = (
    payload_json
    .replace("<", "\\u003c")
    .replace(">", "\\u003e")
    .replace("&", "\\u0026")
    .replace("\u2028", "\\u2028")
    .replace("\u2029", "\\u2029")
)

document = (
    BIQ_HTML
    .replace("__BIQ_CSS__", BIQ_CSS)
    .replace("__BIQ_DATA__", payload_json)
)

(biq_web_dir / "index.html").write_text(
    document,
    encoding="utf-8"
)

biq_url = eval_js(
    "google.colab.kernel.proxyPort(7865)"
)

biq_url = biq_url.rstrip("/") + "/?v=" + str(int(time.time()))

print("BorsaIQ Premium 9.1 hazır!")

display(HTML(
    f'<a href="{html.escape(biq_url, quote=True)}" '
    'target="_blank" rel="noopener noreferrer">'
    'BORSAIQ PREMIUM TERMİNALİNİ AÇ</a>'
))

# %% Cell 86
from google.colab.output import eval_js
from pathlib import Path
from IPython.display import HTML, display
import json
import html
import time

biq_web_dir = Path("/content/borsaiq_web")
biq_web_dir.mkdir(exist_ok=True)

payload_json = json.dumps(
    biq_build_payload(),
    ensure_ascii=False,
    allow_nan=False
)

payload_json = (
    payload_json
    .replace("<", "\\u003c")
    .replace(">", "\\u003e")
    .replace("&", "\\u0026")
    .replace("\u2028", "\\u2028")
    .replace("\u2029", "\\u2029")
)

document = (
    BIQ_HTML
    .replace("__BIQ_CSS__", BIQ_CSS)
    .replace("__BIQ_DATA__", payload_json)
)

(biq_web_dir / "index.html").write_text(
    document,
    encoding="utf-8"
)

biq_url = eval_js(
    "google.colab.kernel.proxyPort(7865)"
)

biq_url = biq_url.rstrip("/") + "/?v=" + str(int(time.time()))

print("BorsaIQ Premium 9.2.2 hazır!")
print("Gerçek veri bağlantıları güncellendi.")

display(HTML(
    f'<a href="{html.escape(biq_url, quote=True)}" '
    'target="_blank" rel="noopener noreferrer">'
    'BORSAIQ PREMIUM TERMİNALİNİ AÇ</a>'
))

# %% Cell 90
from google.colab.output import eval_js
from pathlib import Path
from IPython.display import HTML, display
import json
import html
import time

biq_web_dir = Path("/content/borsaiq_web")
biq_web_dir.mkdir(exist_ok=True)

payload_json = json.dumps(
    biq_build_payload(),
    ensure_ascii=False,
    allow_nan=False
)

payload_json = (
    payload_json
    .replace("<", "\\u003c")
    .replace(">", "\\u003e")
    .replace("&", "\\u0026")
    .replace("\u2028", "\\u2028")
    .replace("\u2029", "\\u2029")
)

document = (
    BIQ_HTML
    .replace("__BIQ_CSS__", BIQ_CSS)
    .replace("__BIQ_DATA__", payload_json)
)

(biq_web_dir / "index.html").write_text(
    document,
    encoding="utf-8"
)

biq_url = eval_js(
    "google.colab.kernel.proxyPort(7865)"
)

biq_url = biq_url.rstrip("/") + "/?v=" + str(int(time.time()))

print("BorsaIQ Premium 9.3 hazır!")

display(HTML(
    f'<a href="{html.escape(biq_url, quote=True)}" '
    'target="_blank" rel="noopener noreferrer">'
    'BORSAIQ PREMIUM TERMİNALİNİ AÇ</a>'
))
