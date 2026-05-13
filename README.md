# Time-Series ML Feature Engineering

**Machine learning pipeline for Meal vs No-Meal classification using CGM physiological time-series data.**

This project demonstrates an end-to-end data mining and machine learning workflow for noisy physiological time-series data. It extracts structured training windows from continuous glucose monitor readings and insulin pump logs, engineers signal-processing features, trains a classifier, and generates submission-ready predictions.

## Why This Project Matters

Real-world time-series data is messy: timestamps are asynchronous, sensor readings can be missing, labels must be inferred from event logs, and the signal that matters is often hidden in trends rather than raw values. This project focuses on the engineering work behind applied ML: robust extraction, preprocessing, feature engineering, model training, and reproducible inference.

## What It Does

The pipeline classifies 24-point CGM windows as:

```text
1 = Meal
0 = No Meal
```

It uses insulin pump carbohydrate entries to identify meal events and builds no-meal samples from windows that are safely separated from meal activity.

## Engineering Highlights

- Built a modular ML pipeline for physiological time-series classification
- Parsed and aligned asynchronous CGM and insulin pump timestamps
- Implemented Meal and No-Meal extraction logic with contamination checks
- Handled missing sensor data using thresholding and interpolation
- Engineered raw, differential, statistical, trapezoidal area, FFT, and second-derivative features
- Trained a Random Forest classifier with balanced class handling
- Separated reusable source modules from training and prediction scripts
- Added compatibility entrypoints for assignment-style autograders
- Included unit tests for preprocessing, feature generation, and extraction behavior

## Repository Structure

```text
time-series-ml-feature-engineering/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── src/
│   └── cgm_meal_detection/
│       ├── __init__.py
│       ├── config.py
│       ├── data_loader.py
│       ├── preprocessing.py
│       ├── feature_engineering.py
│       ├── extraction.py
│       ├── model.py
│       └── pipeline.py
│
├── scripts/
│   ├── train.py
│   └── predict.py
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_features.py
│   └── test_extraction.py
│
├── data/
│   ├── raw/
│   └── sample/
│
├── models/
├── outputs/
└── docs/
    └── project_overview.md
```

## Data Files

Place the training and test files under `data/raw/`:

```text
data/raw/CGMData.csv
data/raw/InsulinData.csv
data/raw/CGM_patient2.csv
data/raw/Insulin_patient2.csv
data/raw/test.csv
```

The dataset is not included in this repository because it may be course-provided or private.

## Feature Engineering

Each 24-point CGM window is transformed into a fixed-length feature vector using:

- normalized CGM signal: `x - x[0]`
- first derivative: `diff(x)`
- second derivative signal
- max, min, standard deviation
- max/min/std of first derivative
- trend: mean of last six points minus mean of first six points
- trapezoidal area under the normalized curve
- FFT second-largest magnitude
- FFT third-largest magnitude

These features capture glucose level changes, rate of change, short-term trend, signal energy, and frequency-domain behavior.

## Model

The final classifier is a Random Forest:

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    min_samples_split=6,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42,
    n_jobs=1,
)
```

## How to Run

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add data files

Copy the CSV files into:

```text
data/raw/
```

### 4. Train the model

```bash
python scripts/train.py
```

This creates:

```text
models/model.pkl
```

### 5. Generate predictions

```bash
python scripts/predict.py
```

This creates:

```text
outputs/Result.csv
```

## Autograder Compatibility

For environments that expect root-level files, this repo also includes:

```text
train.py
test.py
```

Those scripts expect files in the current working directory:

```text
CGMData.csv
InsulinData.csv
CGM_patient2.csv
Insulin_patient2.csv
test.csv
```

and produce:

```text
model.pkl
Result.csv
```

## Run Tests

```bash
pytest
```

## Skills Demonstrated

- Time-series data mining
- Machine learning pipeline design
- Feature engineering
- Signal-processing features with FFT
- Missing-data handling
- Classification model training
- Modular Python project structure
- Reproducible train/inference workflow
- Unit testing

## Resume Summary

Developed a machine learning pipeline to classify Meal vs No-Meal events from CGM time-series data using feature engineering, FFT, differential, and statistical features with Random Forest models and robust preprocessing logic.
