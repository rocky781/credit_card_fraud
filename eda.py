"""
Exploratory Data Analysis Module for Credit Card Fraud Detection
Analyzes patterns and class imbalance in the dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def get_class_distribution(df):
    """
    Get distribution of fraudulent vs normal transactions
    
    Args:
        df: DataFrame with 'Class' column
        
    Returns:
        Series with class distribution
    """
    return df['Class'].value_counts()


def get_fraud_statistics(df):
    """
    Get statistics for fraudulent transactions
    
    Args:
        df: DataFrame with 'Amount' and 'Class' columns
        
    Returns:
        Dictionary with fraud statistics
    """
    fraud_df = df[df['Class'] == 1]
    
    stats = {
        'count': len(fraud_df),
        'total_amount': fraud_df['Amount'].sum(),
        'mean_amount': fraud_df['Amount'].mean(),
        'median_amount': fraud_df['Amount'].median(),
        'max_amount': fraud_df['Amount'].max(),
        'min_amount': fraud_df['Amount'].min()
    }
    return stats


def get_normal_statistics(df):
    """
    Get statistics for normal transactions
    
    Args:
        df: DataFrame with 'Amount' and 'Class' columns
        
    Returns:
        Dictionary with normal transaction statistics
    """
    normal_df = df[df['Class'] == 0]
    
    stats = {
        'count': len(normal_df),
        'total_amount': normal_df['Amount'].sum(),
        'mean_amount': normal_df['Amount'].mean(),
        'median_amount': normal_df['Amount'].median(),
        'max_amount': normal_df['Amount'].max(),
        'min_amount': normal_df['Amount'].min()
    }
    return stats


def plot_class_distribution(df, save_path=None):
    """
    Plot class distribution (imbalanced)
    
    Args:
        df: DataFrame with 'Class' column
        save_path: Optional path to save plot
    """
    plt.figure(figsize=(10, 6))
    
    colors = ['lightgreen', 'salmon']
    labels = ['Normal', 'Fraud']
    
    plt.subplot(1, 2, 1)
    plt.pie(df['Class'].value_counts(), labels=labels, autopct='%1.3f%%', 
             colors=colors, startangle=90)
    plt.title('Transaction Distribution')
    
    plt.subplot(1, 2, 2)
    df['Class'].value_counts().plot(kind='bar', color=['lightgreen', 'salmon'])
    plt.title('Transaction Count by Class')
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.xticks([0, 1], ['Normal', 'Fraud'], rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def plot_amount_distribution(df, save_path=None):
    """
    Plot amount distribution for normal vs fraud
    
    Args:
        df: DataFrame with 'Amount' and 'Class' columns
        save_path: Optional path to save plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Normal transactions
    axes[0].hist(df[df['Class'] == 0]['Amount'], bins=50, color='lightgreen', alpha=0.7)
    axes[0].set_title('Normal Transaction Amounts')
    axes[0].set_xlabel('Amount')
    axes[0].set_ylabel('Frequency')
    axes[0].set_xlim(0, 2500)
    
    # Fraud transactions
    axes[1].hist(df[df['Class'] == 1]['Amount'], bins=50, color='salmon', alpha=0.7)
    axes[1].set_title('Fraud Transaction Amounts')
    axes[1].set_xlabel('Amount')
    axes[1].set_ylabel('Frequency')
    axes[1].set_xlim(0, 2500)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def plot_correlation_matrix(df, save_path=None):
    """
    Plot correlation matrix
    
    Args:
        df: DataFrame with numerical columns
        save_path: Optional path to save plot
    """
    plt.figure(figsize=(12, 10))
    
    # Select a subset of features for better visualization
    features = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V14', 'V17', 'Amount', 'Class']
    available_features = [f for f in features if f in df.columns]
    
    corr = df[available_features].corr()
    
    sns.heatmap(corr, annot=False, cmap='coolwarm', center=0)
    plt.title('Correlation Matrix')
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def perform_eda(df):
    """
    Perform complete exploratory data analysis
    
    Args:
        df: DataFrame to analyze
    """
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    # Class distribution
    print("\n1. Class Distribution:")
    dist = get_class_distribution(df)
    print(f"   Normal: {dist[0]} ({dist[0]/len(df)*100:.2f}%)")
    print(f"   Fraud: {dist[1]} ({dist[1]/len(df)*100:.2f}%)")
    
    # Fraud statistics
    print("\n2. Fraud Transaction Statistics:")
    fraud_stats = get_fraud_statistics(df)
    print(f"   Count: {fraud_stats['count']}")
    print(f"   Mean Amount: ${fraud_stats['mean_amount']:.2f}")
    print(f"   Median Amount: ${fraud_stats['median_amount']:.2f}")
    print(f"   Max Amount: ${fraud_stats['max_amount']:.2f}")
    
    # Normal statistics
    print("\n3. Normal Transaction Statistics:")
    normal_stats = get_normal_statistics(df)
    print(f"   Count: {normal_stats['count']}")
    print(f"   Mean Amount: ${normal_stats['mean_amount']:.2f}")
    print(f"   Median Amount: ${normal_stats['median_amount']:.2f}")
    print(f"   Max Amount: ${normal_stats['max_amount']:.2f}")
    
    # Key insight
    print("\n4. Key Insights:")
    print(f"   - Dataset is highly imbalanced (ratio: 1:{dist[0]//dist[1]})")
    print(f"   - Average fraud amount (${fraud_stats['mean_amount']:.2f}) is higher than normal (${normal_stats['mean_amount']:.2f})")


if __name__ == "__main__":
    from data_loader import load_data
    
    df = load_data('creditcard.csv')
    perform_eda(df)
