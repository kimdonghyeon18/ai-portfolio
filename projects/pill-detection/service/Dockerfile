FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py model.py classes.json ./
COPY static ./static
COPY models ./models
RUN useradd app
USER app
# ORT_THREADS는 서버에 배정한 CPU 수와 같게 둔다
ENV PORT=8080 ORT_THREADS=2
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port $PORT"]
