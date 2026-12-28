# Network Traffic Anomaly Detection

A supervised machine learning pipeline for detecting anomalous and malicious network flows (port scans, SYN/UDP floods, data exfiltration, and brute-force attempts) in imbalanced traffic data.

## Overview

Network intrusion datasets are heavily skewed toward benign traffic (~95%+ normal flows), which causes standard classifiers without class weighting to predict only the majority class (high accuracy, zero recall/F1 on attacks). This project addresses that with:

- **Leakage-free preprocessing**: `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` are fit strictly on the training split after a stratified train/test split.
- **Per-flow feature engineering**: Derives packet/byte ratios (`bytes_per_packet_sent`, `bytes_per_packet_recv`, `byte_ratio`, `packet_ratio`), throughput rates (`bytes_per_sec`, `packets_per_sec`), and privileged destination port indicators.
- **Class-balanced training**: Supports `RandomForestClassifier(class_weight="balanced")`, `XGBClassifier(scale_pos_weight=...)`, and `SVC(class_weight="balanced")`.

## Project Structure

```
├── data/
│   ├── raw/                        # Synthetic network-flow dataset (50,000 flows)
│   └── model/                      # Saved trained model artifact
├── notebooks/
│   └── Cyberattack_detection_on_network_systems.ipynb
├── src/
│   ├── config.py                   # Paths, feature lists, and hyperparameters
│   ├── generate_data.py            # Synthetic network-flow generator
│   ├── features.py                 # Per-flow feature engineering
│   ├── utils.py                    # Data loading, stratified split, preprocessing
│   ├── model.py                    # Model training, prediction, serialization
│   └── main.py                     # End-to-end training and evaluation entrypoint
├── test/
│   └── test_pipeline.py
└── requirements.txt
```

## Results

Evaluated on a stratified 20% holdout split (10,000 flows, 524 anomalies) of `data/raw/synthetic_network_traffic.csv` using `RandomForestClassifier(class_weight="balanced")`:

| Metric | Score |
|---|---|
| Accuracy | 0.9950 |
| Precision (Anomaly) | 0.9702 |
| Recall (Anomaly) | 0.9332 |
| F1 Score (Anomaly) | 0.9514 |
| ROC-AUC | 0.9697 |
| PR-AUC | 0.9458 |

## Getting Started

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Generate dataset (if needed) and run training + evaluation
python -m src.generate_data
python -m src.main
```

## Dataset Note

`data/raw/synthetic_network_traffic.csv` is synthetically generated (`src/generate_data.py`) to model normal traffic alongside four anomaly profiles (floods, port scans, exfiltration, and brute-force connections) with ~0.3% label noise.
