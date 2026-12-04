FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .

RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY src/ ./src
COPY mlruns/ ./mlruns/

EXPOSE 7860

CMD ["python","-m","src.serving.ui.app"]