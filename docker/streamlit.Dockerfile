FROM python:3.12-slim
WORKDIR /app
COPY requirements-ml.txt requirements-app.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements-ml.txt -r /tmp/requirements-app.txt
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
