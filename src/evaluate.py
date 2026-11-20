import json
from datetime import datetime
import joblib
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from src.config import PROCESSED_DIR, MODEL_PATH, METRICS_PATH, HISTORY_PATH, TARGET, LABELS, MIN_ACCURACY


def evaluate_model():
    """Task 4: evaluate on the test set, save metrics, fail if quality is too low."""
    model = joblib.load(MODEL_PATH)
    X_test = pd.read_csv(PROCESSED_DIR / 'X_test.csv')
    y_test = pd.read_csv(PROCESSED_DIR / 'y_test.csv')[TARGET]
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    raw_report = classification_report(y_test, y_pred, labels=LABELS, output_dict=True)
    report = {
        label: ({metric: value for metric, value in scores.items() if metric != 'support'}
                if isinstance(scores, dict) else scores)
        for label, scores in raw_report.items()
    }
    metrics = {'accuracy': accuracy,
               'roc_auc': roc_auc_score(y_test, y_proba, multi_class='ovr'),
               'labels': LABELS,
               'confusion_matrix': confusion_matrix(y_test, y_pred, labels=LABELS).tolist(),
               'report': report,
               'n_test': len(y_test),
               'trained_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
               'sklearn_version': sklearn.__version__}
    json.dump(metrics, open(METRICS_PATH, 'w'), indent=2)
    row = pd.DataFrame([{'date': metrics['trained_at'], 'accuracy': round(accuracy, 4),
                         'f1_macro': round(report['macro avg']['f1-score'], 4),
                         'recall_high': round(report['High']['recall'], 4)}])
    row.to_csv(HISTORY_PATH, mode='a', header=not HISTORY_PATH.exists(), index=False)
    print(f'accuracy={accuracy:.3f}')
    if accuracy < MIN_ACCURACY:
        raise ValueError(f'Quality gate failed: accuracy {accuracy:.3f} < {MIN_ACCURACY}')
    return accuracy
