<img src="screenshots/borsaiq-banner.png" alt="BorsaIQ project banner" width="100%">

**[English](README.md)** | [Türkçe](README.tr.md)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=black) ![scikit-learn](https://img.shields.io/badge/scikit--learn-E66D16?style=flat-square&logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-2B6A4A?style=flat-square) ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=flat-square&logo=html5&logoColor=white) ![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=flat-square&logo=css&logoColor=white) ![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black)

# BorsaIQ

BorsaIQ brings data mining and machine learning research on six financial assets into an interactive financial terminal. Explore historical market behavior, macroeconomic relationships, and held-out model performance from one interface.

## Market Overview

<img src="screenshots/documentation/market-overview.png" alt="BorsaIQ Market Overview with candlestick chart and watchlist" width="100%">

*Banner market graphics are illustrative. The terminal preview masks price and volume fields without confirmed sharing permission.*

## Research Highlights

| Measure | Value |
| :--- | ---: |
| Historical price observations | 35,667 |
| Financial assets | 6 |
| Classification algorithms | 8 |
| Model comparisons | 48 |
| Final models | 6 |
| Held-out test observations | 5,347 |
| Financial terminal pages | 8 |
| Successful system checks | 103 |

## Research Design

The study covers gold, silver, Brent, WTI, USD/TRY and EUR/TRY. The last price observation is **11 December 2026**. Models classify the direction of the next available price observation as up, flat or down. Training, validation and final testing use chronological splits.

| Source | Role |
| :--- | :--- |
| Aethereal Commodity Prices | Historical precious metal and oil futures |
| TCMB EVDS | USD/TRY and EUR/TRY buying rates |
| FRED | CPIAUCSL, FEDFUNDS and DTWEXBGS |
| Caldara–Iacoviello GPR | Daily and monthly geopolitical risk measures |
| Kaggle historical FX archive | Auxiliary FX comparison |

## Data Mining Methodology

- **Data preparation:** check dates and values, align different frequencies and build asset-specific features.
- **Exploratory analysis:** Pearson and Spearman correlations, FED rate regimes and daily or monthly GPR comparisons.
- **Pattern discovery:** Apriori support, confidence and lift; K-Means and Single Linkage cluster diagnostics.
- **Classification:** compare eight algorithms across the six assets. Regression experiments form a separate analysis.

## Model Comparison

Mean validation metrics across six assets, ordered by Macro F1.

| Algorithm | Runs | Accuracy | Balanced accuracy | Macro F1 |
| :--- | ---: | ---: | ---: | ---: |
| KNN | 6 | 55.16% | 38.27% | 0.376 |
| Random Forest | 6 | 55.99% | 36.98% | 0.368 |
| XGBoost | 6 | 55.64% | 36.76% | 0.366 |
| ID3 | 6 | 55.22% | 36.05% | 0.358 |
| Gini | 6 | 55.57% | 35.56% | 0.339 |
| Logistic Regression | 6 | 55.42% | 35.34% | 0.337 |
| Twoing | 6 | 54.62% | 34.86% | 0.331 |
| C4.5 | 6 | 55.20% | 35.17% | 0.323 |

## Final Test Results

| Asset | Model | Test observations | Accuracy | Balanced accuracy | Macro F1 | Strongest baseline Macro F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gold | Gini | 989 | 53.08% | 35.56% | 0.354 | 0.323 |
| Silver | KNN | 989 | 51.77% | 51.51% | 0.343 | 0.320 |
| Brent | XGBoost | 723 | 50.62% | 33.74% | 0.339 | 0.320 |
| WTI | KNN | 990 | 50.71% | 33.72% | 0.336 | 0.327 |
| USD/TRY | ID3 | 828 | 78.38% | 36.16% | 0.359 | 0.387 |
| EUR/TRY | Random Forest | 828 | 54.47% | 34.19% | 0.318 | 0.339 |

Four models exceeded the strongest baseline on Macro F1. Persistence performed better for USD/TRY and EUR/TRY. USD/TRY reached 78.38% accuracy and 36.16% balanced accuracy, so the metrics should be read together.

Source reports are `algorithm_summary.csv` and `final_test_results.csv`. Values are rounded for presentation.

## Financial Terminal Features

- Historical candlesticks where OHLC is available, volume panels, SMA 20/50/200, Bollinger Bands, MACD and RSI.
- Asset watchlist, period returns, volatility, drawdown and normalized performance.
- Macroeconomic and GPR matrices, Apriori network and clustering diagnostics.
- Validation comparison, held-out metrics and saved prediction cards for six assets.

## Application Screenshots

<table>
  <tr>
    <td width="50%" valign="top"><strong>Asset Analysis</strong><br><a href="screenshots/documentation/silver-asset-analysis.png"><img src="screenshots/documentation/silver-asset-analysis.png" alt="Asset Analysis" width="100%"></a><br>Silver returns, volatility and drawdown.</td>
    <td width="50%" valign="top"><strong>Economic Analysis</strong><br><a href="screenshots/documentation/economic-analysis.png"><img src="screenshots/documentation/economic-analysis.png" alt="Economic Analysis" width="100%"></a><br>Pearson and Spearman matrices for five indicators.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><strong>Geopolitical Risk</strong><br><a href="screenshots/documentation/geopolitical-risk.png"><img src="screenshots/documentation/geopolitical-risk.png" alt="Geopolitical Risk" width="100%"></a><br>Monthly GPR indicators and asset return correlations.</td>
    <td width="50%" valign="top"><strong>Apriori Analysis</strong><br><a href="screenshots/apriori-analysis.png"><img src="screenshots/apriori-analysis.png" alt="Apriori Analysis" width="100%"></a><br>Rule counts and the antecedent-to-outcome network.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><strong>Clustering Analysis</strong><br><a href="screenshots/documentation/clustering-analysis.png"><img src="screenshots/documentation/clustering-analysis.png" alt="Clustering Analysis" width="100%"></a><br>K-Means and Single Linkage scores and cluster sizes.</td>
    <td width="50%" valign="top"><strong>Model Laboratory</strong><br><a href="screenshots/model-laboratory.png"><img src="screenshots/model-laboratory.png" alt="Model Laboratory" width="100%"></a><br>Balanced accuracy across eight validation algorithms.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><strong>AI Predictions</strong><br><a href="screenshots/documentation/ai-predictions.png"><img src="screenshots/documentation/ai-predictions.png" alt="AI Predictions" width="100%"></a><br>Saved next-observation predictions and held-out test metrics.</td>
    <td width="50%" valign="top"><strong>About these previews</strong><br>The screens show the historical research workflow. Price fields without confirmed sharing permission are masked.</td>
  </tr>
</table>

## System Architecture

```mermaid
flowchart TD
    Sources --> Clean
    Clean --> Features
    Features --> EDA
    Features --> Mining
    Features --> Train
    Train --> Eval
    EDA --> Terminal
    Mining --> Terminal
    Eval --> Terminal
    Sources["Data sources"]
    Clean["Cleaning and time alignment"]
    Features["Feature engineering"]
    EDA["Exploratory analysis"]
    Mining["Apriori and clustering"]
    Train["Chronological splits and training"]
    Eval["Validation and final test"]
    Terminal["Financial terminal"]
```

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| Research environment | Python 3.13, Google Colab |
| Data and modeling | pandas, NumPy, SciPy, scikit-learn, XGBoost |
| Analysis visuals and serialization | Matplotlib, Seaborn, joblib, cloudpickle |
| Financial terminal | HTML5, CSS3, JavaScript, Canvas |

Spring Boot, FastAPI, React and PostgreSQL belong to an unfinished web integration. The completed terminal runs through the Colab workflow.

## Repository Structure

```text
BorsaIQ/
├── README.md
├── README.tr.md
├── requirements-colab.txt
├── ml/notebooks/BorsaIQ_GitHub.ipynb
└── screenshots/
    ├── borsaiq-banner.png
    ├── apriori-analysis.png
    ├── model-laboratory.png
    └── documentation/  # six adapted screen previews
```

## Google Colab Setup

1. Open [BorsaIQ_GitHub.ipynb](ml/notebooks/BorsaIQ_GitHub.ipynb) in Colab with a CPU runtime.
2. Review [requirements-colab.txt](requirements-colab.txt). The notebook includes an earlier environment check for Python 3.13 and pinned dependencies.
3. Put your authorized source files in `MyDrive/BorsaIQ/data/raw/`. The loading cells specify the filenames. To inspect saved results, use your own authorized copies of `data/processed/`, `reports/` and `models/final/`.
4. Use the terminal and report binding cells to inspect saved results. The earlier Gradio prototype uses `share=True`. Skip that prototype when working with private data. The full analysis requires separately obtained inputs.

## Test Status

The original Colab run recorded **103 passed system checks, 0 failed, and 4 scientific warnings**. These checks cover the research workflow and terminal data. Model performance is reported in the independent test table.

## Limitations and Future Work

- **Four clustering warnings.** The profile experiment used fixed K=3 for every asset. The comparison used K=2 for gold, silver, Brent and WTI, and K=3 for USD/TRY and EUR/TRY. The four warnings record the different K values for the first group.
- **Cluster balance.** Single Linkage put approximately 99.95–99.98% of observations in its largest cluster. High Silhouette scores should be interpreted with this imbalance. The K-Means profiles use original feature units: returns and SMA distances are percentages, volatility is the standard deviation of percentage returns over 20 observations, RSI uses points and Bollinger position is unitless.
- **Timing and interpretation.** Official release dates and vintage revisions for macroeconomic series were not fully verified. Economic and geopolitical correlations are observational. Model probabilities have no verified calibration.
- **Data rights and scope.** Raw and processed data, trained models, detailed reports and price-embedded HTML remain outside the public package. KNN artifacts may contain training samples. The terminal uses historical data and is intended for research only. It does not provide investment advice.
- **Next work.** Verify release calendars and vintages, run walk-forward evaluation, expand approved demos and complete the separate web integration.

## Developer

**Abdullah Demirel** · Computer Engineering · [GitHub](https://github.com/AbdullahDemirel)
