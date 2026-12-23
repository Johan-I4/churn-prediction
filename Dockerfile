FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Opcional: docker build --build-arg WITH_LLM=1 ... instala el SDK de Anthropic.
ARG WITH_LLM=0
COPY requirements-llm.txt .
RUN if [ "$WITH_LLM" = "1" ]; then pip install --no-cache-dir -r requirements-llm.txt; fi

COPY src ./src
COPY prompts ./prompts
COPY docs ./docs
COPY data ./data

# Entrena dentro de la imagen para que el modelo siempre coincida
# con la versión de scikit-learn instalada en el contenedor.
RUN python -m src.train --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv

# La API solo lee archivos: no necesita permisos de administrador.
RUN useradd --system --no-create-home api
USER api

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=2s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
