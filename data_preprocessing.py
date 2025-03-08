"""
Data Preprocessing Module for Credit Card Fraud Detection
Handles scaling and handling imbalanced data
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


def scale_amount(df):
    """
    Scale the Amount column using StandardScaler
    
    Args:
        df: DataFrame with 'Amount' column
        
    Returns:
        DataFrame with scaled Amount
    """
    df = df.copy()
    scaler = StandardScaler()
    df['Amount_Scaled'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
    return df, scaler


def remove_time_column(df):
    """
    Remove the Time column
    
    Args:
        df: DataFrame with 'Time' column
        
    Returns:
        DataFrame without Time column
    """
    df = df.copy()
    if 'Time' in df.columns:
        df = df.drop('Time', axis=1)
    return df


def apply_smote(X, y, random_state=42):
    """
    Apply SMOTE to handle imbalanced data
    
    Args:
        X: Features
        y: Labels
        random_state: Random seed
        
    Returns:
        Resampled X and y
    """
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    return X_resampled, y_resampled


def apply_undersampling(X, y, random_state=42):
    """
    Apply random undersampling
    
    Args:
        X: Features
        y: Labels
        random_state: Random seed
        
    Returns:
        Resampled X and y
    """
    rus = RandomUnderSampler(random_state=random_state)
    X_resampled, y_resampled = rus.fit_resample(X, y)
    return X_resampled, y_resampled


def split_data(df, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets
    
    Args:
        df: DataFrame with features and target
        test_size: Proportion for testing
        random_state: Random seed
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    from sklearn.model_selection import train_test_split
    
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test


def preprocess_data(df, use_smote=True, random_state=42):
    """
    Complete preprocessing pipeline
    
    Args:
        df: Raw DataFrame
        use_smote: Whether to apply SMOTE
        random_state: Random seed
        
    Returns:
        Preprocessed X_train, X_test, y_train, y_test, scaler
    """
    df = df.copy()
    
    # Scale Amount
    df, scaler = scale_amount(df)
    
    # Drop Time column
    df = remove_time_column(df)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(df, random_state=random_state)
    
    # Apply SMOTE to training data only
    if use_smote:
        X_train, y_train = apply_smote(X_train, y_train, random_state)
    
    return X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":
    from data_loader import load_data
    
    df = load_data('creditcard.csv')
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    
    print("Preprocessing complete!")
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Training class distribution: {dict(y_train.value_counts())}")
