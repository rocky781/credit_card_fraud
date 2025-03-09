"""
Feature analysis module for fraud detection
"""

import pandas as pd
import numpy as np


def get_important_features(df, model=None):
    """Get important features for fraud detection"""
    features = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
               'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
               'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount']
    
    return features


def analyze_fraud_patterns(df):
    """Analyze patterns in fraudulent transactions"""
    fraud_df = df[df['Class'] == 1]
    
    patterns = {
        'avg_amount': fraud_df['Amount'].mean(),
        'median_amount': fraud_df['Amount'].median(),
        'max_amount': fraud_df['Amount'].max(),
        'min_amount': fraud_df['Amount'].min(),
        'std_amount': fraud_df['Amount'].std()
    }
    
    return patterns


if __name__ == "__main__":
    from data_loader import load_data
    df = load_data('creditcard.csv')
    print(analyze_fraud_patterns(df))
