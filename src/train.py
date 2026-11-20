import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.config import RAW_CSV, PROCESSED_DIR, MODELS_DIR, MODEL_PATH, TARGET
from src.data import check_data, load_split
from src.preprocessing import build_preprocessor


def prepare_data():
    """Task 1: check the raw data, split 80/20 (stratified) and save the 4 files."""
    check_data(pd.read_csv(RAW_CSV))
    X_train, X_test, y_train, y_test = load_split(RAW_CSV)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(PROCESSED_DIR / 'X_train.csv', index=False)
    X_test.to_csv(PROCESSED_DIR / 'X_test.csv', index=False)
    y_train.to_csv(PROCESSED_DIR / 'y_train.csv', index=False)
    y_test.to_csv(PROCESSED_DIR / 'y_test.csv', index=False)
    print(f'train={len(X_train)} test={len(X_test)}')


def preprocess_data():
    """Task 2: fit the preprocessing on train only, check the result, save it."""
    X_train = pd.read_csv(PROCESSED_DIR / 'X_train.csv')
    X_test = pd.read_csv(PROCESSED_DIR / 'X_test.csv')
    pre = build_preprocessor()
    train_prep = pre.fit_transform(X_train)
    test_prep = pre.transform(X_test)
    if train_prep.isna().any().any() or test_prep.isna().any().any():
        raise ValueError('NaN left after preprocessing')
    train_prep.to_csv(PROCESSED_DIR / 'train_prep.csv', index=False)
    test_prep.to_csv(PROCESSED_DIR / 'test_prep.csv', index=False)
    print(f'preprocessed shapes: {train_prep.shape} {test_prep.shape}')


def train_model():
    """Task 3: train the full pipeline (preprocessing + Logistic Regression) and save it."""
    X_train = pd.read_csv(PROCESSED_DIR / 'X_train.csv')
    y_train = pd.read_csv(PROCESSED_DIR / 'y_train.csv')[TARGET]
    model = Pipeline([('prep', build_preprocessor()),
                      ('model', LogisticRegression(C=10, max_iter=1000))])
    model.fit(X_train, y_train)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f'model saved: {MODEL_PATH}')
