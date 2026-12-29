# Time Series Data — Hugging Face Spaces (Docker)
# Serves Flask + Keras LSTM on port 7860 as non-root uid 1000.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/home/user \
    FLASK_HOST=0.0.0.0 \
    FLASK_PORT=7860 \
    FLASK_DEBUG=0

RUN useradd -m -u 1000 user

WORKDIR /app

# Install CPU-only TensorFlow (much smaller than full CUDA wheel) + app deps
COPY requirements.txt .
RUN pip install --upgrade pip && \
    grep -v '^tensorflow' requirements.txt > /tmp/req-no-tf.txt && \
    pip install tensorflow-cpu>=2.15 gunicorn>=22 && \
    pip install -r /tmp/req-no-tf.txt && \
    rm /tmp/req-no-tf.txt

COPY --chown=user:user . /app

# Ensure runtime directories exist and belong to uid 1000
RUN mkdir -p data/raw data/processed models reports/figures reports/results /tmp/matplotlib && \
    chown -R user:user /app /tmp/matplotlib

USER user

EXPOSE 7860

# Single worker + threads avoids duplicate TF runtimes and SQLite lock contention
CMD ["gunicorn", "-b", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "300", "app:app"]
