FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts

# Mount data/ at runtime (Chroma, bm25, csv, local model)
ENV PYTHONPATH=/app
ENV EMBEDDING_DEVICE=cpu

EXPOSE 7860

CMD ["python", "-m", "app.ui.gradio_app"]
