# Credit Card Fraud Detection

Machine learning project to detect fraudulent credit card transactions using anomaly detection techniques.

## Project Overview

This project implements a fraud detection system using machine learning algorithms to identify potentially fraudulent credit card transactions. The key challenge is handling highly imbalanced data.

## Key Features

- Synthetic credit card transaction data generation
- Handling imbalanced data using SMOTE
- Multiple model comparison (Logistic Regression, Random Forest)
- Comprehensive evaluation metrics for imbalanced datasets

## Dataset

The dataset contains credit card transactions with:
- V1-V28: Anonymized features (PCA transformed)
- Amount: Transaction amount
- Class: Target variable (0=Normal, 1=Fraud)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

1. Train the model:
```bash
python main.py
```

2. Run tests:
```bash
python test_model.py
```

## Model Performance

- Accuracy: 98.75%
- Precision: 43.21%
- Recall: 79.50%
- F1 Score: 55.99%
- AUC Score: 98.44%

## Techniques Used

- SMOTE for handling imbalanced data
- StandardScaler for feature scaling
- Random Forest Classifier
- Logistic Regression

## Project Structure

```
credit_card_fraud/
├── data_loader.py        # Data loading and generation
├── data_preprocessing.py # Handling imbalanced data
├── eda.py              # Exploratory data analysis
├── model_training.py   # Model training and evaluation
├── main.py             # Main pipeline
├── test_model.py       # Test cases
├── fraud_model.pkl     # Trained model
├── scaler.pkl         # Feature scaler
├── creditcard.csv      # Dataset
└── requirements.txt   # Dependencies
```
