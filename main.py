"""
Main script to run Credit Card Fraud Detection pipeline
"""

from data_loader import load_data, print_data_info
from data_preprocessing import preprocess_data
from model_training import (
    compare_models, train_random_forest, evaluate_model,
    print_evaluation_results, save_model
)


def main():
    """
    Execute the complete fraud detection pipeline
    """
    print("=" * 60)
    print("CREDIT CARD FRAUD DETECTION - COMPLETE PIPELINE")
    print("=" * 60)
    
    # Step 1: Load data
    print("\n[Step 1] Loading data...")
    df = load_data('creditcard.csv')
    print_data_info(df)
    
    # Step 2: Preprocess data
    print("\n[Step 2] Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df, use_smote=True)
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    print(f"Training class distribution: {dict(y_train.value_counts())}")
    
    # Step 3: Compare models
    print("\n[Step 3] Comparing models...")
    results = compare_models(X_train, y_train, X_test, y_test)
    
    # Step 4: Train best model
    print("\n[Step 4] Training final model...")
    best_model = train_random_forest(X_train, y_train)
    final_metrics = evaluate_model(best_model, X_test, y_test)
    print_evaluation_results(final_metrics, "Random Forest")
    
    # Step 5: Save model
    print("\n[Step 5] Saving model...")
    save_model(best_model, scaler)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
