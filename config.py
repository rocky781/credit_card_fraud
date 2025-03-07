# Configuration settings

DATA_CONFIG = {
    'file': 'creditcard.csv',
    'n_samples': 100000,
    'fraud_ratio': 0.01,
    'test_size': 0.2
}

MODEL_CONFIG = {
    'random_forest': {'n_estimators': 100, 'max_depth': 10},
    'logistic_regression': {'max_iter': 1000}
}
