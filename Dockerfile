# Flight delay risk service. The BTS data and the trained model are NOT baked in:
#   docker build -t flight-delay .
#   docker run --rm -v "$PWD/data:/data" -v "$PWD/model:/app/model" flight-delay \
#       python -m flight_delay.train --data /data/Airline_Delay_Cause.csv --out /app/model
#   docker run -p 8000:8000 -v "$PWD/model:/app/model" flight-delay
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt
COPY flight_delay ./flight_delay
RUN useradd --create-home app && mkdir -p /app/model && chown -R app /app
USER app
ENV FLIGHT_MODEL_DIR=/app/model PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD curl -fs http://localhost:8000/health | grep -q '"ok"' || exit 1
CMD ["uvicorn", "flight_delay.api:app", "--host", "0.0.0.0", "--port", "8000"]
