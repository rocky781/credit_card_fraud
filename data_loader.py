"""
Data Loading Module for Credit Card Fraud Detection
Handles loading and generating credit card transaction data
"""

import pandas as pd
import numpy as np


def generate_credit_card_data(n_samples=100000, fraud_ratio=0.01, random_state=42):
    """
    Generate synthetic credit card transaction data
    
    Args:
        n_samples: Number of transactions to generate
        fraud_ratio: Ratio of fraudulent transactions
        random_state: Random seed
        
    Returns:
        DataFrame with transaction data
    """
    np.random.seed(random_state)
    
    # Generate normal transactions
    n_normal = int(n_samples * (1 - fraud_ratio))
    n_fraud = n_samples - n_normal
    
    # Normal transaction features
    normal_data = {
        'Time': np.random.uniform(0, 172800, n_normal),  # seconds in 2 days
        'Amount': np.random.lognormal(4.5, 1.5, n_normal),
        'V1': np.random.normal(0, 1.6, n_normal),
        'V2': np.random.normal(0, 1.6, n_normal),
        'V3': np.random.normal(0, 1.6, n_normal),
        'V4': np.random.normal(0, 1.6, n_normal),
        'V5': np.random.normal(0, 1.6, n_normal),
        'V6': np.random.normal(0, 1.6, n_normal),
        'V7': np.random.normal(0, 1.6, n_normal),
        'V8': np.random.normal(0, 1.6, n_normal),
        'V9': np.random.normal(0, 1.6, n_normal),
        'V10': np.random.normal(0, 1.6, n_normal),
        'V11': np.random.normal(0, 1.6, n_normal),
        'V12': np.random.normal(0, 1.6, n_normal),
        'V13': np.random.normal(0, 1.6, n_normal),
        'V14': np.random.normal(0, 1.6, n_normal),
        'V15': np.random.normal(0, 1.6, n_normal),
        'V16': np.random.normal(0, 1.6, n_normal),
        'V17': np.random.normal(0, 1.6, n_normal),
        'V18': np.random.normal(0, 1.6, n_normal),
        'V19': np.random.normal(0, 1.6, n_normal),
        'V20': np.random.normal(0, 1.6, n_normal),
        'V21': np.random.normal(0, 1.6, n_normal),
        'V22': np.random.normal(0, 1.6, n_normal),
        'V23': np.random.normal(0, 1.6, n_normal),
        'V24': np.random.normal(0, 1.6, n_normal),
        'V25': np.random.normal(0, 1.6, n_normal),
        'V26': np.random.normal(0, 1.6, n_normal),
        'V27': np.random.normal(0, 1.6, n_normal),
        'V28': np.random.normal(0, 1.6, n_normal),
        'Class': [0] * n_normal
    }
    
    # Fraud transaction features (more extreme values)
    fraud_data = {
        'Time': np.random.uniform(0, 172800, n_fraud),
        'Amount': np.random.lognormal(6, 2, n_fraud),
        'V1': np.random.normal(2, 2, n_fraud),
        'V2': np.random.normal(-1.5, 2, n_fraud),
        'V3': np.random.normal(1, 2, n_fraud),
        'V4': np.random.normal(2, 2, n_fraud),
        'V5': np.random.normal(-2, 2, n_fraud),
        'V6': np.random.normal(1, 2, n_fraud),
        'V7': np.random.normal(-1, 2, n_fraud),
        'V8': np.random.normal(0.5, 2, n_fraud),
        'V9': np.random.normal(-1.5, 2, n_fraud),
        'V10': np.random.normal(1.5, 2, n_fraud),
        'V11': np.random.normal(-0.5, 2, n_fraud),
        'V12': np.random.normal(1, 2, n_fraud),
        'V13': np.random.normal(-1, 2, n_fraud),
        'V14': np.random.normal(2, 2, n_fraud),
        'V15': np.random.normal(-0.5, 2, n_fraud),
        'V16': np.random.normal(0.5, 2, n_fraud),
        'V17': np.random.normal(1.5, 2, n_fraud),
        'V18': np.random.normal(-1, 2, n_fraud),
        'V19': np.random.normal(0.5, 2, n_fraud),
        'V20': np.random.normal(-1.5, 2, n_fraud),
        'V21': np.random.normal(0, 2, n_fraud),
        'V22': np.random.normal(-0.5, 2, n_fraud),
        'V23': np.random.normal(0.5, 2, n_fraud),
        'V24': np.random.normal(-1, 2, n_fraud),
        'V25': np.random.normal(1, 2, n_fraud),
        'V26': np.random.normal(-0.5, 2, n_fraud),
        'V27': np.random.normal(0, 2, n_fraud),
        'V28': np.random.normal(0.5, 2, n_fraud),
        'Class': [1] * n_fraud
    }
    
    # Combine data
    df_normal = pd.DataFrame(normal_data)
    df_fraud = pd.DataFrame(fraud_data)
    df = pd.concat([df_normal, df_fraud], ignore_index=True)
    
    # Shuffle
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    # Clip Amount to reasonable values
    df['Amount'] = df['Amount'].clip(0, 25000)
    
    return df


def load_data(file_path='creditcard.csv'):
    """
    Load credit card data from CSV or generate if not exists
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        DataFrame with transaction data
    """
    try:
        df = pd.read_csv(file_path)
        return df
    except FileNotFoundError:
        print("Dataset not found. Generating synthetic data...")
        df = generate_credit_card_data()
        df.to_csv(file_path, index=False)
        print(f"Generated data saved to {file_path}")
        return df


def get_data_info(df):
    """
    Get information about the dataset
    
    Args:
        df: DataFrame to analyze
        
    Returns:
        Dictionary with data information
    """
    info = {
        'shape': df.shape,
        'fraud_count': df['Class'].sum(),
        'normal_count': len(df) - df['Class'].sum(),
        'fraud_ratio': df['Class'].mean() * 100,
        'missing_values': df.isnull().sum().sum(),
        'amount_stats': df['Amount'].describe()
    }
    return info


def print_data_info(df):
    """
    Print detailed information about the dataset
    
    Args:
        df: DataFrame to analyze
    """
    info = get_data_info(df)
    
    print("=" * 60)
    print("CREDIT CARD FRAUD DATA INFORMATION")
    print("=" * 60)
    
    print(f"\nDataset Shape: {info['shape'][0]} rows, {info['shape'][1]} columns")
    print(f"\nTransaction Distribution:")
    print(f"  Normal: {info['normal_count']} ({100-info['fraud_ratio']:.2f}%)")
    print(f"  Fraud: {info['fraud_count']} ({info['fraud_ratio']:.2f}%)")
    print(f"\nMissing Values: {info['missing_values']}")
    print(f"\nAmount Statistics:")
    print(info['amount_stats'])


if __name__ == "__main__":
    df = load_data('creditcard.csv')
    print_data_info(df)
