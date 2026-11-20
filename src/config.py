from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]   # project root
RAW_CSV = BASE_DIR / 'data' / 'raw' / 'student_mental_health.csv'
PROCESSED_DIR = BASE_DIR / 'data' / 'processed'
MODELS_DIR = BASE_DIR / 'models'
LOGS_DIR = BASE_DIR / 'logs'
MODEL_PATH = MODELS_DIR / 'student_risk_pipeline.joblib'
METRICS_PATH = MODELS_DIR / 'metrics.json'
HISTORY_PATH = MODELS_DIR / 'metrics_history.csv'

TARGET = 'Mental_Health_Risk'
LABELS = ['Low', 'Medium', 'High']
MIN_ACCURACY = 0.65   # quality gate: the DAG fails if the model is worse than this
