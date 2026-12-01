FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/models

COPY requirements-api.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-api.txt

COPY src ./src
EXPOSE 8000
ENV OLLAMA_URL=http://host.docker.internal:11434/api/chat
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
