FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Required shared libraries for OpenCV on slim Debian images
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py database.py ./
COPY ml ./ml
COPY models/kaggle_features.csv models/metrics.json ./models/
COPY static ./static
COPY templates ./templates

# Build native Python 3.12 scikit-learn .joblib artifacts from the real 4,000 Kaggle features
RUN python -m ml.train_kaggle --features-csv models/kaggle_features.csv

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
