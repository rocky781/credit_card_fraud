"""
Visualization module for Credit Card Fraud Detection
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_fraud_amount_by_hour(df):
    """Plot fraud amounts by hour of day"""
    df_copy = df.copy()
    df_copy['Hour'] = (df_copy['Time'] / 3600).astype(int)
    
    fraud_by_hour = df_copy[df_copy['Class'] == 1].groupby('Hour')['Amount'].sum()
    
    plt.figure(figsize=(12, 6))
    fraud_by_hour.plot(kind='bar')
    plt.title('Fraud Amount by Hour of Day')
    plt.xlabel('Hour')
    plt.ylabel('Total Fraud Amount')
    plt.tight_layout()
    plt.show()


def plot_feature_distributions(df):
    """Plot distributions of key features"""
    important_features = ['V1', 'V2', 'V3', 'V4', 'V14', 'V17', 'Amount']
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for i, feat in enumerate(important_features):
        if feat in df.columns:
            axes[i].hist(df[df['Class'] == 0][feat], bins=50, alpha=0.5, label='Normal')
            axes[i].hist(df[df['Class'] == 1][feat], bins=50, alpha=0.5, label='Fraud')
            axes[i].set_title(feat)
            axes[i].legend()
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    from data_loader import load_data
    df = load_data('creditcard.csv')
    plot_feature_distributions(df)
