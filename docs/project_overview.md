# Project Overview

This project applies data mining and machine learning to continuous glucose monitoring data. The goal is to detect whether a fixed CGM window corresponds to a meal event or a no-meal period.

## Pipeline

1. Load CGM and insulin pump CSV files.
2. Parse Date and Time columns into timestamps.
3. Identify meal events using positive carbohydrate entries.
4. Extract fixed 24-point CGM windows.
5. Clean missing glucose values using thresholding and interpolation.
6. Generate raw, derivative, statistical, AUC, FFT, and second-derivative features.
7. Train a Random Forest classifier.
8. Predict labels for test windows and write `Result.csv`.

## Design Goal

The project is intentionally structured like a production-style ML codebase rather than a notebook-only assignment. Data loading, preprocessing, extraction, feature engineering, model training, and inference are separated into reusable modules.
