"""
Test cases for Credit Card Fraud Detection
"""

from data_loader import load_data, get_data_info
from data_preprocessing import preprocess_data
from model_training import train_random_forest, evaluate_model


def test_data_loading():
    """Test that data loads correctly"""
    df = load_data('creditcard.csv')
    assert df.shape[0] > 0, "Dataset should have rows"
    assert 'Class' in df.columns, "Class column should exist"
    print("Data loading test: PASSED")


def test_preprocessing():
    """Test that preprocessing works"""
    df = load_data('creditcard.csv')
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    assert X_train.shape[0] > 0, "Training set should have samples"
    assert X_test.shape[0] > 0, "Test set should have samples"
    print("Preprocessing test: PASSED")


def test_model_training():
    """Test that model trains correctly"""
    df = load_data('creditcard.csv')
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    model = train_random_forest(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    assert metrics['accuracy'] > 0.5, "Model should perform better than random"
    print(f"Model training test: PASSED (Accuracy: {metrics['accuracy']:.2f})")


def main():
    """Run all tests"""
    print("=" * 50)
    print("FRAUD DETECTION TESTS")
    print("=" * 50)
    
    test_data_loading()
    test_preprocessing()
    test_model_training()
    
    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
