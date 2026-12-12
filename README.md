# Industrial Predictive Maintenance & Anomaly Detection System

An AI-powered machine learning application that analyzes industrial machine sensor readings to predict potential failures and identify unusual operating patterns. The project includes an interactive Streamlit dashboard for sensor analysis, failure prediction, anomaly detection, and model evaluation.

## Project Overview

Unexpected equipment failures can cause production delays, maintenance costs, and operational disruptions.

This project uses the **AI4I 2020 Predictive Maintenance Dataset** to build machine learning models that analyze sensor measurements and help identify potential machine failures.

## Key Features

- **Exploratory Data Analysis:** Analyze machine sensor readings, failure distributions, and feature relationships.
- **Machine Failure Prediction:** Predict potential machine failures using a Random Forest classifier.
- **Threshold Evaluation:** Compare prediction thresholds to understand the trade-off between precision and recall.
- **Anomaly Detection:** Use Isolation Forest to identify unusual sensor patterns.
- **Interactive Dashboard:** Explore predictions, analytics, and model performance through Streamlit and Plotly.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Models | Random Forest, Isolation Forest |
| Dashboard | Streamlit |
| Model Storage | Joblib |
| Version Control | Git, GitHub |

## Dataset Information

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

- Total records: 10,000
- Total columns: 14
- Normal records: 9,661
- Failure records: 339
- Failure rate: 3.39%

The dataset contains machine operating information, including:

- Machine type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

Machine identifiers and failure-mode columns are excluded from the prediction inputs to avoid data leakage.

## Machine Learning Models

### 1. Random Forest Classifier

A Random Forest classification model is used to predict potential machine failures from sensor readings.

The model uses class balancing to help address the dataset's imbalance between normal and failure records.

**Performance at the default 0.50 threshold:**

| Metric | Result |
|---|---:|
| Accuracy | 97.85% |
| Precision | 69.20% |
| Recall | 66.20% |
| F1-score | 67.70% |
| ROC-AUC | 96.99% |
| PR-AUC | 75.56% |

**Threshold evaluation:**

A lower threshold can identify more failures, but it can also generate more false alarms.

At an experimentally selected threshold of 0.30:

- Failure recall: 83.8%
- Failure precision: 51.8%
- Detected failures: 57 out of 68
- Missed failures: 11

The dashboard uses 0.30 as its experimental prediction threshold. The best operating threshold depends on the relative cost of missed failures and false alarms.

### 2. Isolation Forest

Isolation Forest is used as an unsupervised anomaly detection model.

It is trained using normal training records to identify unusual sensor patterns.

**Evaluation results:**

- Anomaly detection rate: 37.2%
- Recall against the failure labels: 75%
- Precision against the failure labels: 6.85%

The low precision indicates that many normal records are also flagged as anomalies. Therefore, this module is an exploratory anomaly indicator, not a reliable standalone machine failure alarm.

## Project Structure

```text
industrial-predictive-maintenance/
│
├── data/
│   └── ai4i2020.csv
│
├── src/
│   ├── data_analysis.py
│   ├── train_model.py
│   ├── evaluate_thresholds.py
│   └── anomaly_detection.py
│
├── models/
│   ├── machine_failure_model.pkl
│   └── anomaly_detection_model.pkl
│
├── reports/
│   ├── failure_distribution.png
│   ├── sensor_distributions.png
│   ├── sensor_failure_comparison.png
│   └── correlation_heatmap.png
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/gnanasai122/industrial-predictive-maintenance.git
cd industrial-predictive-maintenance
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## Dashboard Modules

1. **Dashboard Overview:** Dataset statistics, failure distribution, machine categories, and sensor visualizations.
2. **Machine Failure Prediction:** Enter machine sensor values and receive a model prediction with a risk score.
3. **Anomaly Detection:** Identify unusual machine operating patterns using Isolation Forest.
4. **Model Performance:** Review evaluation metrics, threshold comparisons, and anomaly detection results.

## Limitations

- The model is trained and evaluated on a benchmark dataset, not live industrial equipment.
- Predictions should not be treated as confirmed equipment failures.
- The prediction threshold is experimental and may need adjustment for real operating conditions.
- Isolation Forest currently produces a relatively high false-positive rate.

## Future Improvements

- Integrate live sensor data.
- Add time-series-based predictive maintenance.
- Improve probability calibration and threshold selection.
- Reduce false positives in anomaly detection.
- Deploy the application to a cloud platform.
- Add maintenance recommendations and alert notifications.

## Disclaimer

This project is developed for educational and demonstration purposes. Model predictions are not a substitute for professional industrial inspection or maintenance decisions.

## Author

**Gnana Sai**

GitHub: https://github.com/gnanasai122