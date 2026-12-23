# Predicción de churn en telecomunicaciones

Modelo que estima qué clientes de una telefónica van a cancelar y decide a quién ofrecer retención según el **beneficio neto**, no según un corte arbitrario de 0.50. Incluye API REST con FastAPI, Docker, 12 consultas SQL, un dashboard en Power BI y pruebas con pytest.

![Tests](https://github.com/Johan-I4/churn-prediction/actions/workflows/tests.yml/badge.svg?branch=main)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)


## Resultados clave

| | |
| :--- | :--- |
| **ROC-AUC en test** | `0.847` (regresión logística, 1,409 clientes nunca vistos en el entrenamiento) |
| **Abandonos detectados** | `72.7 %` de recall con umbral `0.34`, elegido por costos y no por defecto |
| **Beneficio simulado en test** | **16,600** con el modelo, 12,250 con una regla simple y −14,350 si se contacta a todos. Supone cliente perdido = 500, oferta = 50 y que la oferta retiene al 30 %; por debajo de 17.8 % la campaña pierde |
| **Hallazgo de negocio** | Contrato mes a mes con fibra óptica: **54.6 %** de churn, 2.06 veces el promedio |

**Stack:** Python · pandas · scikit-learn · SQLite · FastAPI · Pydantic · RAG (TF-IDF) · Power BI · Docker · pytest · GitHub Actions

> **English summary.** End-to-end churn prediction on the Telco Customer Churn dataset (7,043 customers). Leakage-free scikit-learn pipeline, stratified 5-fold CV across four models, and a cost-based decision threshold (0.34). On the held-out test set: ROC-AUC 0.847 and a simulated net benefit of 16,600, against 12,250 for a simple business rule (assumed: 500 per lost customer, 50 per offer, 30 % offer success; no currency in the dataset). Served through a FastAPI REST API in Docker, with an `/explain` endpoint (exact logistic-regression contributions + TF-IDF retrieval), 12 analytical SQL queries and a Power BI dashboard. Tested with pytest.

## Qué revisar según el puesto

| Si evalúas para… | Empieza por |
| :--- | :--- |
| **ML Engineer / AI Engineer** | [`src/train.py`](src/train.py), [`src/api.py`](src/api.py), [`Dockerfile`](Dockerfile), [`tests/`](tests/) |
| **Data Scientist** | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb), [`src/evaluate.py`](src/evaluate.py), [`src/logreg_scratch.py`](src/logreg_scratch.py), [`reports/`](reports/) |
| **Analista de datos / BI** | [`sql/`](sql/) (12 consultas comentadas), [`powerbi/`](powerbi/) |

## Arquitectura

```mermaid
flowchart LR
    A[CSV Telco<br/>7,043 clientes] --> B[data.py<br/>limpieza]
    B --> C[features.py<br/>variables derivadas]
    C --> D[Pipeline scikit-learn<br/>OneHot + Scaler + modelo]
    D --> E[evaluate.py<br/>umbral por costos]
    E --> F[(churn_pipeline.joblib)]
    F --> G[FastAPI<br/>/predict /explain]
    G --> H[Docker]
    A --> I[(SQLite<br/>3 tablas)]
    I --> J[12 consultas SQL]
    F --> K[export_dashboard_data.py]
    K --> L[Power BI]
```

## Problema

Retener a un cliente cuesta menos que conseguir uno nuevo. Dado el perfil de un cliente (contrato, antigüedad, servicios, cargos), el modelo devuelve su **probabilidad de churn** y una decisión (`churn_prediction`: `true` / `false`) basada en el umbral que maximiza el beneficio neto de la campaña de retención.

## Datos

[Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 clientes, 19 variables predictoras y la columna objetivo `Churn` (≈ 26.54 % de abandono). El CSV ya viene incluido en `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

**Limpieza:** `TotalCharges` viene como texto y tiene 11 valores en blanco, todos de clientes nuevos con `tenure = 0` (aún sin facturación). Se convierten a número y se imputan con `0`.

## Método

1. **Split estratificado 80/20** con semilla fija (`random_state=42`). El 20 % de prueba ($n = 1{,}409$) no se toca hasta la evaluación final.
2. **Pipeline de scikit-learn sin *data leakage*:** recibe el DataFrame crudo y encadena ingeniería de variables → `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`) → estimador, ajustado solo con el conjunto de entrenamiento.
3. **Variables derivadas ([`src/features.py`](src/features.py)):** número de servicios adicionales, cargo mensual relativo a la antigüedad e indicador de cliente nuevo ($\text{tenure} \le 6$ meses).
4. **Validación cruzada estratificada (5 folds):** compara sobre las mismas particiones un baseline mayoritario, regresión logística, Random Forest y `HistGradientBoostingClassifier`, con ROC-AUC como métrica principal.
5. **Umbral por costos ([`src/evaluate.py`](src/evaluate.py)):** elige el corte que maximiza el beneficio neto con predicciones *out-of-fold* del entrenamiento, así el test no influye en la decisión. Supuestos por defecto (configurables con `python -m src.train --help`): cliente perdido $V = 500$, oferta de retención $C = 50$, probabilidad de que la oferta funcione $s = 0.30$. Son supuestos, no mediciones, y el dataset no declara moneda.
6. **Calibración:** el umbral supone que un 0.34 predicho equivale a un 34 % real, así que se mide con el puntaje de Brier y una curva de calibración.
7. **Regresión logística desde cero ([`src/logreg_scratch.py`](src/logreg_scratch.py)):** versión vectorizada en NumPy con descenso de gradiente y la misma penalización L2 que scikit-learn, $\lambda = 1/(Cn)$. Se comparan probabilidades y no solo el AUC: en test difieren 0.0017 de media y 0.014 como máximo tras 5,000 iteraciones.

## Resultados

### Validación cruzada (5 folds en train; media ± desviación)

| Modelo | AUC | Precision | Recall | F1 | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Regresión logística** | `0.8488 ± 0.0113` | `0.6755 ± 0.0295` | `0.5304 ± 0.0394` | `0.5935 ± 0.0295` | `0.8076 ± 0.0116` |
| Random Forest | `0.8440 ± 0.0099` | `0.6727 ± 0.0332` | `0.4890 ± 0.0223` | `0.5660 ± 0.0230` | `0.8010 ± 0.0112` |
| Gradient Boosting (HistGB) | `0.8366 ± 0.0056` | `0.6369 ± 0.0244` | `0.5084 ± 0.0212` | `0.5652 ± 0.0203` | `0.7925 ± 0.0098` |
| Baseline (clase mayoritaria) | `0.5000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.7346 ± 0.0001` |

**¿Y si se ajustan los árboles?** La tabla usa los árboles sin ajustar, y eso favorece a la logística. Con una búsqueda aleatoria de 20 combinaciones por modelo ([`src/tune.py`](src/tune.py)) y 10 folds nuevos, iguales para todos:

| Modelo | AUC sin ajustar | AUC ajustado | Diferencia contra la logística | p (Nadeau-Bengio) |
| :--- | :---: | :---: | :---: | :---: |
| Regresión logística | `0.8490` | – | – | – |
| Random Forest | `0.8446` | `0.8473` | `−0.0017` | 0.26 |
| Gradient Boosting (HistGB) | `0.8358` | `0.8497` | `+0.0007` | 0.65 |

**Por qué regresión logística:** no porque gane, sino porque empata. HistGB ajustado queda 0.0007 por encima, una diferencia que no se distingue del azar, y eso con una comparación algo optimista a favor de los árboles, porque se ajustaron con los mismos clientes. A igual rendimiento se eligió la logística, que es más simple y permite explicar cada predicción de forma exacta (ver `/explain`).

### Evaluación final en test (umbral = `0.34`)

Con 73.46 % de clientes que se quedan, `accuracy` por sí sola engaña: un modelo que nunca predice churn ya acierta 73 %. Por eso se priorizan ROC-AUC y el equilibrio entre recall (abandonos capturados) y precision (eficiencia de la campaña).

| Métrica | Valor en test |
| :--- | :---: |
| **Umbral de decisión** | `0.34` |
| **ROC-AUC** | `0.8468` |
| **Recall** | `72.73 %` |
| **Precision** | `56.20 %` |
| **F1-Score** | `0.6340` |
| **Accuracy (baseline `73.46 %`)** | `77.71 %` |

**Matriz de confusión en test ($n = 1{,}409$):** TP = 272, FP = 212, FN = 102, TN = 823.

![Curva precision-recall](reports/precision_recall.png)

### Calibración

![Curva de calibración](reports/calibration.png)

El puntaje de Brier, $\frac{1}{n}\sum_i (p_i - y_i)^2$, es `0.1335`, frente a `0.1949` de predecir siempre la tasa media. En la zona que decide a quién contactar (probabilidad entre 0.24 y 0.44) el modelo predice en promedio 33.3 % y se fue el 32.7 %. Por eso el umbral encontrado por búsqueda, `0.34`, coincide con el teórico $C/(sV) = 1/3$.

### Beneficio neto simulado

$B = TP \cdot s \cdot V - \text{contactados} \cdot C$. Es una simulación: sirve para comparar estrategias entre sí, no para anunciar una ganancia.

| Estrategia en test | Contactados | Precision | Recall | Beneficio simulado |
| :--- | :---: | :---: | :---: | :---: |
| **Modelo (umbral `0.34`)** | 484 | 56.2 % | 72.7 % | **16,600** |
| Regla sin modelo: mes a mes con fibra óptica | 421 | 52.7 % | 59.4 % | 12,250 |
| Contactar a todos | 1,409 | 26.5 % | 100 % | −14,350 |
| No contactar a nadie | 0 | – | – | 0 |

La regla es un `WHERE` de SQL. El modelo la supera en este conjunto de test, pero es una sola partición: la diferencia exacta cambiaría con otra.

**¿Y si la oferta retiene menos de lo supuesto?** El resultado depende sobre todo de $s$, que solo se conocería con un experimento A/B:

| Tasa de éxito $s$ | Beneficio con umbral `0.34` | Umbral recalculado $C/(sV)$ | Beneficio con ese umbral |
| :---: | :---: | :---: | :---: |
| 0.10 | −10,600 | 1.00 (no contactar) | 0 |
| 0.15 | −3,800 | 0.67 | 1,225 |
| 0.20 | 3,000 | 0.50 | 4,900 |
| **0.30** (supuesto) | **16,600** | 0.33 | 16,700 |
| 0.40 | 30,200 | 0.25 | 29,950 |

Con el umbral `0.34`, el punto de equilibrio es $s = 17.8\,\%$. Si $s$ cambia, hay que recalcular el umbral.

## Hallazgos de negocio (SQL)

El CSV se carga en SQLite en 3 tablas (`clientes`, `servicios`, `facturacion`). La carpeta [`sql/`](sql/) tiene el esquema y 12 consultas comentadas con `JOIN`, `HAVING`, CTE y funciones de ventana. Las pruebas comparan los resultados de SQL contra pandas.

- **Contrato mes a mes con fibra óptica:** churn de **54.61 %**, unas 2.06 veces el promedio global (26.54 %).
- **Primer año:** más de la mitad de las bajas (**55.5 %**) ocurre en los primeros 12 meses.
- **Cheque electrónico:** es el método de pago con más churn en los tres tipos de contrato (53.73 % en mes a mes).
- **Ingreso en riesgo:** los clientes mes a mes concentran el **46.97 %** de su ingreso mensual en cuentas que se dieron de baja.

Diagrama de tablas y guía de consultas en [`sql/README.md`](sql/README.md).

## Dashboard en Power BI

![Dashboard de churn en Power BI](powerbi/captura_dashboard.png)

Dashboard de una página: tarjetas de clientes, churn e ingreso en bajas; churn por contrato, antigüedad y método de pago; distribución por nivel de riesgo. Los datos salen de un script probado con pytest (`python -m src.export_dashboard_data`).

- **Sin leakage:** cada cliente lleva su `split` (`train`/`test`) con la misma partición de `src/train.py`. AUC, precision y recall salen solo de test, y el script se detiene si no coinciden con `reports/metrics.json`.
- Guía, modelo de datos, medidas DAX y lista de verificación en [`powerbi/`](powerbi/). Las medidas DAX y el Power Query se validan a mano con esa lista, no en las pruebas automáticas.

## API

| Endpoint | Qué hace |
| :--- | :--- |
| `GET /health` | Estado del servicio |
| `POST /predict` | Probabilidad de churn, decisión y umbral usado |
| `POST /explain` | Lo mismo, más los factores que suben y bajan el riesgo y un texto en lenguaje de negocio |

Los contratos de entrada y salida están definidos con Pydantic v2 ([`src/schemas.py`](src/schemas.py)). Devuelven HTTP `422`:

- **Campos inválidos:** una categoría o un tipo que no existe, como `"Contract": "Three year"`.
- **Clientes imposibles:** campos válidos que se contradicen, como `"InternetService": "No"` con `"OnlineSecurity": "Yes"`. Una prueba confirma que las reglas aceptan a los 7,043 clientes reales.

**Cómo funciona `/explain`:**

- **Factores exactos:** en regresión logística, `logit = intercepto + Σ coeficiente × valor`. Cada término es la contribución de una variable ([`src/explain.py`](src/explain.py)), y una prueba verifica que la suma reproduce `predict_proba`. No son valores SHAP.
- **Variables redundantes, juntas:** el cargo mensual se deduce de los servicios (R² = 0.999) y el cargo total de antigüedad × cargo mensual (R² = 0.999), así que su reparto individual no significa nada. Se muestran sumadas en dos factores, con el detalle en `components`.
- **RAG mínimo:** [`src/rag/`](src/rag/) divide `docs/knowledge/*.md` por encabezados y recupera los fragmentos más parecidos con TF-IDF. No usa embeddings. Antes descarta los datos de segmentos a los que el cliente no pertenece.
- **Fuentes que sí influyeron:** `context_sources` cita solo los fragmentos que recibió quien redactó el texto (1 la plantilla, 3 el backend externo).
- **Texto:** por defecto, plantilla determinista (`LLM_BACKEND=template`, sin red). Hay un backend opcional con la API de Anthropic ([`prompts/explicar_churn.md`](prompts/explicar_churn.md)); si falla, la API vuelve a la plantilla. Ese backend solo se ha probado con un cliente falso, no contra la API real.
- **Credenciales:** solo por variables de entorno; `.env` está en `.gitignore` y `.dockerignore`. No hace falta ninguna para el uso normal (ver [Configuración opcional](#configuración-opcional-env)).

## Cómo ejecutarlo

Requiere Python 3.12 o superior (probado en 3.12 y 3.14). Las dependencias tienen versión exacta: son las que generaron las cifras de `reports/`. En cada push a `main` y en cada pull request, GitHub Actions entrena el modelo, corre las pruebas en 3.12 y 3.14, y construye y arranca la imagen de Docker.

```bash
git clone https://github.com/Johan-I4/churn-prediction.git
cd churn-prediction

python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

**1. Entrenar el modelo** (genera `models/churn_pipeline.joblib` y actualiza `reports/`):

```bash
python -m src.train --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

**2. Levantar la API** (documentación interactiva en <http://127.0.0.1:8000/docs>):

```bash
uvicorn src.api:app --reload

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 79.85, "TotalCharges": 958.20
  }'
```

Respuesta esperada:

```json
{"churn_probability": 0.57909, "churn_prediction": true, "threshold": 0.34}
```

**3. Con Docker** (el modelo se entrena durante el `build` para que coincida con la versión de scikit-learn del contenedor; la API corre sin permisos de administrador y con `HEALTHCHECK`):

```bash
docker build -t telco-churn-api .
docker run -d -p 8000:8000 --name churn-service telco-churn-api
```

**4. Pruebas, SQL y modelo desde cero:**

```bash
pytest -v                      # si ya entrenaste, también comprueba las cifras de este README
python -m src.build_db         # crea data/churn.db
python -m src.run_queries      # ejecuta las 12 consultas
python -m src.logreg_scratch   # compara la versión NumPy contra scikit-learn
python -m src.tune             # ajusta los árboles; tarda bastante y no hace falta para la API
```

### Configuración opcional (`.env`)

Sin configurar nada, `/explain` usa la plantilla. Para el backend de Anthropic, copia `.env.example` a `.env` y complétalo. El archivo **no se carga solo**, hay que pasarlo al arrancar:

```bash
pip install -r requirements-llm.txt
uvicorn src.api:app --env-file .env

# Con Docker, el SDK se incluye al construir la imagen
docker build --build-arg WITH_LLM=1 -t telco-churn-api .
docker run -d -p 8000:8000 --env-file .env telco-churn-api
```

<details>
<summary><b>Estructura del proyecto</b></summary>

```text
├── data/                    # Dataset crudo (CSV) y base SQLite local (churn.db)
├── notebooks/01_eda.ipynb   # Análisis exploratorio con pandas
├── sql/                     # Esquema SQLite y 12 consultas analíticas
├── docs/knowledge/          # Base de conocimiento Markdown para el RAG de /explain
├── prompts/                 # Plantillas de prompts para explicación con LLM
├── src/
│   ├── data.py              # Carga y limpieza
│   ├── features.py          # Variables derivadas
│   ├── modeling.py          # Preprocesamiento y modelos candidatos
│   ├── evaluate.py          # Métricas y umbral por costos
│   ├── train.py             # Validación cruzada, evaluación y serialización (.joblib)
│   ├── tune.py              # Ajuste acotado de los árboles y comparación pareada
│   ├── logreg_scratch.py    # Regresión logística vectorizada en NumPy
│   ├── schemas.py           # Contratos de entrada/salida (Pydantic v2)
│   ├── api.py               # FastAPI (/health, /predict, /explain)
│   ├── explain.py           # Contribuciones por cliente y explicaciones
│   ├── llm_client.py        # Cliente LLM opcional
│   ├── prompts.py           # Carga de plantillas de prompts
│   ├── rag/                 # Recuperación TF-IDF sobre docs/knowledge/
│   ├── export_dashboard_data.py  # CSV para Power BI
│   ├── build_db.py          # Crea la base SQLite
│   └── run_queries.py       # Ejecuta las consultas de sql/queries/
├── powerbi/                 # Dashboard (.pbix), medidas DAX, Power Query y guía
├── tests/                   # Pruebas unitarias, de API, SQL y exportación (pytest)
├── reports/                 # Métricas (JSON/CSV), curva PR y resumen
├── .github/workflows/       # Integración continua (pruebas y Docker)
├── Dockerfile               # Imagen de producción (python:3.14-slim)
├── requirements.txt         # Dependencias de producción
├── requirements-dev.txt     # Desarrollo, pruebas y notebooks
└── requirements-llm.txt     # Backend LLM opcional
```

</details>

## Limitaciones

- Dataset público y estático; en producción haría falta monitorear *data drift* y reentrenar periódicamente.
- El umbral `0.34` depende de los supuestos de costos y de la tasa de éxito de la oferta.
- El modelo mide asociación, no causalidad: cambiar el tipo de contrato no garantiza por sí solo que el cliente se quede.
- Las contribuciones de `/explain` también son asociaciones; las variables más redundantes se muestran agrupadas, pero el signo de un factor no indica qué pasaría si se cambiara.
- La búsqueda de hiperparámetros es acotada (20 combinaciones por modelo); una más amplia podría encontrar árboles algo mejores.

## Próximos pasos

- Explicabilidad global y local con SHAP y análisis de errores por segmento.
- Registro de experimentos con MLflow.

## Autor

**Johan Alberto Schiavón Girela** · Estudiante de Ingeniería en Inteligencia Artificial y Ciencia de Datos (UVM) · [LinkedIn](https://www.linkedin.com/in/johan-schiavon)

## Licencia

Código bajo licencia MIT (ver [`LICENSE`](LICENSE)). El dataset pertenece a IBM y se distribuye en Kaggle bajo sus propios términos.
