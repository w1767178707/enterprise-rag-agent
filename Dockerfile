FROM python:3.11-slim
WORKDIR /app
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt
COPY . /app
WORKDIR /app/backend
EXPOSE 8010
CMD ["python", "-m", "app.main"]
