"""Airflow DAG: data preparation -> preprocessing -> training -> evaluation.
Pedagogical project: the model is NOT a diagnostic tool."""
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))   # so that "import src..." works inside Airflow

from src.config import LOGS_DIR
from src.train import prepare_data, preprocess_data, train_model
from src.evaluate import evaluate_model

log = logging.getLogger(__name__)


def notify_failure(context):
    """Called by Airflow each time a task fails: writes the error in logs/failures.log."""
    ti = context['task_instance']
    msg = (f"{datetime.now():%Y-%m-%d %H:%M:%S} | dag={ti.dag_id} task={ti.task_id} "
           f"try={ti.try_number} | {context.get('exception')}")
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOGS_DIR / 'failures.log', 'a') as f:
        f.write(msg + '\n')
    log.error(msg)


default_args = {
    'owner': 'student',
    'retries': 2,                                  # re-run a failed task 2 times
    'retry_delay': timedelta(minutes=2),           # wait between two tries
    'execution_timeout': timedelta(minutes=15),    # kill a task that runs too long
    'on_failure_callback': notify_failure,
}

with DAG(
    dag_id='student_risk_pipeline',
    description='Prepare, preprocess, train and evaluate the student risk model',
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule='0 3 * * 1',          # every Monday at 03:00
    catchup=False,                 # do not replay missed past runs
    max_active_runs=1,             # never two runs at the same time
    tags=['ml', 'pedagogical'],
) as dag:

    t1 = PythonOperator(task_id='prepare_data', python_callable=prepare_data)
    t2 = PythonOperator(task_id='preprocess_data', python_callable=preprocess_data)
    t3 = PythonOperator(task_id='train_model', python_callable=train_model)
    t4 = PythonOperator(task_id='evaluate_model', python_callable=evaluate_model)

    t1 >> t2 >> t3 >> t4
