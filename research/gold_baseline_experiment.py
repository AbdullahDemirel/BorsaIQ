# Source: ml/notebooks/BorsaIQ_GitHub.ipynb.
# Colab cell extracts share notebook state. Cell numbers are one-based.

# %% Cell 2
from google.colab import drive
from pathlib import Path
drive.mount("/content/drive")
ROOT = Path("/content/drive/MyDrive/BorsaIQ")
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
for folder in (RAW, PROCESSED, MODELS, REPORTS):
    folder.mkdir(parents=True, exist_ok=True)
print("Kaynak:", RAW / "commodity-prices.csv")

# %% Cell 4
import sys, platform, hashlib, json, io, zipfile
from datetime import datetime, timezone
from importlib.metadata import version
from google.colab import files
EXPECTED = {"numpy":"2.4.6","pandas":"2.2.3","scipy":"1.16.3",
            "scikit-learn":"1.6.1","joblib":"1.6.0","threadpoolctl":"3.8.0"}
actual = {name: version(name) for name in EXPECTED}
if sys.version_info[:2] != (3, 13) or actual != EXPECTED:
    raise RuntimeError(f"Colab sürümü değişmiş: Python {sys.version_info[:2]}, paketler {actual}. Güncelleme yapılmadı.")
print("Python", sys.version, "paketler", actual)
source = RAW / "commodity-prices.csv"
if not source.is_file():
    raise FileNotFoundError(f"Drive ham veri dosyası bulunamadı: {source}")
raw = source.read_bytes()
sha = hashlib.sha256(raw).hexdigest().upper()
if sha != "EB16A631F05219FB0B3D84A671C721CF55492BC52C59C2C22E91C6FEAFC27FA7":
    raise ValueError("Ham CSV SHA-256 yerel doğrulama envanteriyle uyuşmuyor.")
print("Kaynak SHA-256 doğrulandı:", sha)

# %% Cell 6
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
import joblib
frame = pd.read_csv(io.BytesIO(raw))
required = {"date","symbol","open","high","low","close","volume"}
if not required.issubset(frame.columns):
    raise ValueError(f"Eksik sütunlar: {sorted(required-set(frame.columns))}")
gold = frame.loc[frame["symbol"].eq("GC=F"), ["date","close"]].copy()
gold["date"] = pd.to_datetime(gold["date"], format="%Y-%m-%d", errors="raise")
gold["close"] = pd.to_numeric(gold["close"], errors="raise")
if gold["date"].duplicated().any() or gold["close"].isna().any() or (gold["close"] <= 0).any():
    raise ValueError("Altın tarihinde tekrar, geçersiz veya sıfır/negatif kapanış.")
gold = gold.loc[gold["date"].dt.weekday < 5].sort_values("date").reset_index(drop=True)
if len(gold) < 500:
    raise ValueError("Altın veri sayısı yetersiz.")
gold["return_1"] = gold["close"].pct_change()
gold["lag_return_1"] = gold["return_1"].shift(1)
gold["lag_return_2"] = gold["return_1"].shift(2)
gold["ma_ratio_5"] = gold["close"] / gold["close"].rolling(5, min_periods=5).mean() - 1
gold["volatility_5"] = gold["return_1"].rolling(5, min_periods=5).std()
gold["next_close"] = gold["close"].shift(-1)
gold["target"] = (gold["next_close"] > gold["close"]).astype(int)
FEATURES = ["return_1","lag_return_1","lag_return_2","ma_ratio_5","volatility_5"]
rows = gold.dropna(subset=FEATURES+["next_close"]).reset_index(drop=True)
split = int(len(rows) * .8)
train = rows.iloc[:split-1].copy()  # sınırdaki etiket (t+1) değerlendirme tarafına uzanmasın
test = rows.iloc[split:].copy()
if len(train) < 100 or len(test) < 20:
    raise ValueError("Kronolojik ayrım için veri yetersiz.")
X_train = train[FEATURES]; y_train = train["target"]
X_test = test[FEATURES]; y_test = test["target"]
assert train["date"].max() < test["date"].min()
assert rows.iloc[split-1]["date"] not in set(train["date"]) | set(test["date"])
print("Altın", len(gold), "train",len(train),"test",len(test),
      "aralıklar",str(train["date"].min()),str(train["date"].max()),
      str(test["date"].min()),str(test["date"].max()))

# %% Cell 8
SEED = 42
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
model = Pipeline([("scale", StandardScaler()),
                  ("classifier", LogisticRegression(max_iter=500, random_state=SEED))])
model.fit(X_train, y_train)
def evaluate(estimator):
    pred = estimator.predict(X_test)
    return {"accuracy":float(accuracy_score(y_test,pred)),
            "balanced_accuracy":float(balanced_accuracy_score(y_test,pred)),
            "macro_f1":float(f1_score(y_test,pred,average="macro",zero_division=0)),
            "confusion_matrix":confusion_matrix(y_test,pred,labels=[0,1]).tolist()}
metrics = {"baseline":evaluate(baseline),"logistic_regression":evaluate(model),
           "test_size":len(test),"class_order":[0,1]}
print(json.dumps(metrics,indent=2,ensure_ascii=False))

# %% Cell 10
from pathlib import Path
model_id = "gold-next-session-direction"
model_version = "integration-0.1"
sample_values = {name:float(X_test.iloc[0][name]) for name in FEATURES}
sample_vector = np.asarray([[sample_values[n] for n in FEATURES]], dtype=float)
sample_prob = model.predict_proba(sample_vector)[0]
sample_class = int(model.predict(sample_vector)[0])
assert list(model.classes_) == [0,1]
schema = {"feature_names":FEATURES,"types":{n:"finite_float" for n in FEATURES},
          "units":{n:"ratio" for n in FEATURES},"missing_policy":"reject",
          "as_of":"kapanış t; yalnız t ve önceki gözlemler; bir sonraki hafta içi kayıt hedef"}
manifest = {"schema_version":1,"model_id":model_id,"version":model_version,
            "artifact":"model.joblib","task":"binary_next_session_direction",
            "horizon_observations":1,"class_order":[0,1],
            "files":["manifest.json","model.joblib","feature-schema.json","model-metadata.json",
                     "metrics.json","training-config.json","requirements-lock.txt","environment.json",
                     "sample-input.json","expected-output.json","checksums.sha256"]}
metadata = {"asset":"GC=F","source_sha256":sha,"generated_at_utc":datetime.now(timezone.utc).isoformat(),
            "train_start":str(train["date"].min().date()),"train_end":str(train["date"].max().date()),
            "test_start":str(test["date"].min().date()),"test_end":str(test["date"].max().date()),
            "training_rows":len(train),"test_rows":len(test),
            "warning":"Futures tarih etiketleri ve finansal performans doğrulanmamıştır."}
config = {"seed":SEED,"split":"chronological_80_20","boundary_gap_rows":1,
          "horizon_observations":1,"pipeline":{"scaler":"StandardScaler","classifier":"LogisticRegression",
          "max_iter":500},"baseline":"DummyClassifier most_frequent"}
environment = {"python":sys.version,"python_major_minor":"3.13","os":platform.platform(),
               "architecture":platform.machine(),"packages":actual}
sample = {"features":sample_values,"feature_order":FEATURES}
expected_out = {"class_id":sample_class,"class_order":[0,1],
                "probabilities":{str(i):float(sample_prob[i]) for i in (0,1)},
                "tolerance":{"atol":1e-6,"rtol":1e-5}}
content = {}
def put_json(name,obj):
    content[name] = (json.dumps(obj,ensure_ascii=False,indent=2)+"\n").encode("utf-8")
put_json("manifest.json",manifest)
buffer=io.BytesIO();joblib.dump(model,buffer);content["model.joblib"]=buffer.getvalue()
for name,obj in [("feature-schema.json",schema),("model-metadata.json",metadata),
                 ("metrics.json",metrics),("training-config.json",config),
                 ("environment.json",environment),("sample-input.json",sample),
                 ("expected-output.json",expected_out)]:
    put_json(name,obj)
content["requirements-lock.txt"] = ("Python==3.13.18\n"+"\n".join(f"{k}=={v}" for k,v in actual.items())+"\n").encode()
content["checksums.sha256"] = ("\n".join(f"{hashlib.sha256(content[n]).hexdigest()}  {n}" for n in sorted(content))+"\n").encode("ascii")
out=MODELS / "borsaiq-gold-direction.zip"
with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as z:
    for name,blob in content.items():
        z.writestr(name,blob)
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None and set(z.namelist()) == set(manifest["files"])
print("Model ZIP:",out,"SHA-256:",hashlib.sha256(Path(out).read_bytes()).hexdigest())
files.download(out)
print("Drive model dosyası:", out)
print("İndirilen ZIP'i Windows BorsaIQ/models/incoming/ içine koyun; yazdırılan SHA-256 özetini kaydedin.")
