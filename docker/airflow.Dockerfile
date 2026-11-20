FROM apache/airflow:2.10.5-python3.12
COPY requirements-ml.txt /tmp/requirements-ml.txt
RUN pip install --no-cache-dir -r /tmp/requirements-ml.txt \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt"
# folder for the Airflow database (writable by the group 0)
RUN mkdir -p /opt/airflow/db && chmod -R g+rwX /opt/airflow/db
