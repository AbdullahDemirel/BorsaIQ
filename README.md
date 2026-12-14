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

### Asset Analysis

Silver returns, volatility and drawdown.

<img src="screenshots/documentation/silver-asset-analysis.png" alt="Asset Analysis" width="100%">

### Economic Analysis

Pearson and Spearman matrices for five indicators.

<img src="screenshots/documentation/economic-analysis.png" alt="Economic Analysis" width="100%">

### Geopolitical Risk

Monthly GPR indicators and asset return correlations.

<img src="screenshots/documentation/geopolitical-risk.png" alt="Geopolitical Risk" width="100%">

### Apriori Analysis

Rule counts and the antecedent-to-outcome network.

<img src="screenshots/apriori-analysis.png" alt="Apriori Analysis" width="100%">

### Clustering Analysis

K-Means and Single Linkage scores and cluster sizes.

<img src="screenshots/documentation/clustering-analysis.png" alt="Clustering Analysis" width="100%">

### Model Laboratory

Balanced accuracy across eight validation algorithms.

<img src="screenshots/model-laboratory.png" alt="Model Laboratory" width="100%">

### AI Predictions

Saved next-observation predictions and held-out test metrics.

<img src="screenshots/documentation/ai-predictions.png" alt="AI Predictions" width="100%">

### About these previews

The screens show the historical research workflow. Price fields without confirmed sharing permission are masked.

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
├── ml/notebooks/         # Colab workflow and execution order
│   └── BorsaIQ_GitHub.ipynb
├── research/             # data preparation, analysis, training and evaluation
├── interface/            # terminal template, styles, scripts and Colab bindings
└── screenshots/
    ├── borsaiq-banner.png
    ├── apriori-analysis.png
    ├── model-laboratory.png
    └── documentation/  # six adapted screen previews
```

### Research source

The following cell numbers refer to the checked-in notebook and start at 1. Each Python extract marks its source cells with `# %% Cell N`. The notebook remains the execution entry point. The extracts use shared Colab variables and Drive paths, and several stages read files produced by earlier cells.

| Notebook cells | Source in `research/` |
| :--- | :--- |
| 2, 4, 6, 8, 10 | `gold_baseline_experiment.py` for the initial gold experiment and model export |
| 12–16, 18–22, 24–27 | `data_preparation.py`, `exploratory_analysis.py`, `feature_engineering.py` for cleaning, exploratory analysis, targets and chronological splits |
| 29–32, 34–39 | `apriori.py`, `clustering.py` for association rules, K-Means and Single Linkage |
| 41–46 | `decision_tree_workflow.py` for data setup (41) and comparison (46), with `decision_tree_id3.py`, `decision_tree_c45.py`, `decision_tree_gini.py` and `decision_tree_twoing.py` for cells 42–45 |
| 48–53, 54–56 | `knn.py`, `return_regression.py` for KNN validation and numerical return models |
| 58, 59, 60, 61–65, 66 | `logistic_regression.py`, `random_forest.py`, `xgboost_classifier.py`, `model_evaluation.py`, `model_artifacts.py` for training, model comparison, held-out testing and artifact handling |

### Financial terminal source

The terminal source comes from cells 69–92. The earlier Gradio prototypes (67–68) remain in the notebook. `interface/terminal_templates.py` reads the HTML template `terminal.html.in`, base stylesheet `terminal.css` and browser code `terminal.js`. The AI panel and premium upgrade each have separate CSS and JavaScript files. Template placeholders receive the runtime payload from the notebook. The HTML template contains no embedded price observations.

The Python extracts cover payload construction (69), template loading (70–71), price, report and prediction inputs (73–77), the AI panel (78), the premium upgrade (82), report checks and updates (84–85, 87–89), and final checks (91–92). The display and Colab serving cells (72, 79–81, 83, 86, 90) run at their original positions among those stages. This flow depends on earlier research state or separately authorized data, reports and models. The extracted files were checked for syntax. Standalone execution and end-to-end browser behavior remain unverified.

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
