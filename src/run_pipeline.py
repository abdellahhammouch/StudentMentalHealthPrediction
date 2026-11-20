"""Runs the 4 steps in order (without Airflow): python -m src.run_pipeline"""
from src.train import prepare_data, preprocess_data, train_model
from src.evaluate import evaluate_model

if __name__ == '__main__':
    prepare_data()
    preprocess_data()
    train_model()
    evaluate_model()
