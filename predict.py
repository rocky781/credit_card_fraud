"""
Prediction script for Credit Card Fraud Detection
"""

import pickle
import pandas as pd
from data_preprocessing import scale_amount, remove_time_column


def load_model(model_path='fraud_model.pkl', scaler_path='scaler.pkl'):
    """Load trained model and scaler"""
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler


def predict_transaction(transaction_data, model, scaler):
    """
    Predict if a transaction is fraudulent
    
    Args:
        transaction_data: Dictionary with transaction features
        model: Trained model
        scaler: Fitted scaler
        
    Returns:
        Prediction (0 = Normal, 1 = Fraud)
    """
    df = pd.DataFrame([transaction_data])
    
    # Scale amount
    df['Amount_Scaled'] = scaler.transform(df['Amount'].values.reshape(-1, 1))
    df = df.drop('Amount', axis=1)
    
    # Predict
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0]
    
    return prediction, probability


def main():
    """Example predictions"""
    print("=" * 50)
    print("FRAUD DETECTION PREDICTOR")
    print("=" * 50)
    
    model, scaler = load_model()
    
    # Test transactions
    normal = {'V1': 0.5, 'V2': -0.3, 'V3': 0.2, 'V4': 0.1, 'V5': -0.2,
              'V6': 0.3, 'V7': -0.1, 'V8': 0.2, 'V9': -0.3, 'V10': 0.1,
              'V11': 0.2, 'V12': -0.1, 'V13': 0.3, 'V14': -0.2, 'V15': 0.1,
              'V16': -0.3, 'V17': 0.2, 'V18': 0.1, 'V19': -0.2, 'V20': 0.3,
              'V21': -0.1, 'V22': 0.2, 'V23': 0.1, 'V24': -0.2, 'V25': 0.3,
              'V26': -0.1, 'V27': 0.2, 'V28': 0.1, 'Amount': 50}
    
    pred, prob = predict_transaction(normal, model, scaler)
    print(f"\nNormal transaction: {'FRAUD' if pred == 1 else 'NORMAL'}")
    print(f"Probability: Normal={prob[0]:.2f}, Fraud={prob[1]:.2f}")


if __name__ == "__main__":
    main()
