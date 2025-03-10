"""
Model Training Module for Credit Card Fraud Detection
Handles training models for fraud detection with imbalanced data
"""

import pickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)


def train_logistic_regression(X_train, y_train):
    """
    Train Logistic Regression model
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Trained model
    """
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, n_estimators=100):
    """
    Train Random Forest model
    
    Args:
        X_train: Training features
        y_train: Training labels
        n_estimators: Number of trees
        
    Returns:
        Trained model
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Dictionary with evaluation metrics
    """
    y_pred = model.predict(X_test)
    
    # Get probability scores if available
    try:
        y_prob = model.predict_proba(X_test)[:, 1]
        auc_score = roc_auc_score(y_test, y_prob)
    except:
        auc_score = None
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1_score': f1_score(y_test, y_pred, zero_division=0),
        'auc_score': auc_score,
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'classification_report': classification_report(y_test, y_pred, zero_division=0)
    }
    
    return metrics


def print_evaluation_results(metrics, model_name="Model"):
    """
    Print evaluation results
    
    Args:
        metrics: Dictionary with evaluation metrics
        model_name: Name of the model
    """
    print("=" * 60)
    print(f"{model_name} EVALUATION RESULTS")
    print("=" * 60)
    
    print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    if metrics['auc_score']:
        print(f"AUC Score: {metrics['auc_score']:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(metrics['confusion_matrix'])
    
    print(f"\nClassification Report:")
    print(metrics['classification_report'])


def compare_models(X_train, y_train, X_test, y_test):
    """
    Compare multiple models
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Dictionary with model results
    """
    models = {
        'Logistic Regression': train_logistic_regression(X_train, y_train),
        'Random Forest': train_random_forest(X_train, y_train)
    }
    
    results = {}
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    
    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test)
        results[name] = metrics
        print(f"\n{name}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1_score']:.4f}")
        if metrics['auc_score']:
            print(f"  AUC Score: {metrics['auc_score']:.4f}")
    
    return results


def save_model(model, scaler, model_path='fraud_model.pkl', scaler_path='scaler.pkl'):
    """
    Save trained model and scaler
    
    Args:
        model: Trained model
        scaler: Fitted scaler
        model_path: Path to save model
        scaler_path: Path to save scaler
    """
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"Model saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")


def load_model(model_path='fraud_model.pkl', scaler_path='scaler.pkl'):
    """
    Load trained model and scaler
    
    Args:
        model_path: Path to model file
        scaler_path: Path to scaler file
        
    Returns:
        model, scaler
    """
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    
    return model, scaler


if __name__ == "__main__":
    from data_loader import load_data
    from data_preprocessing import preprocess_data
    
    df = load_data('creditcard.csv')
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    
    results = compare_models(X_train, y_train, X_test, y_test)
