# Análisis de sentimiento de reseñas de restaurantes

Proyecto Integrador – Tópicos y Programación Avanzada (UAGRM).
Clasifica reseñas de restaurantes en español como **negativo / neutro / positivo** con NLP (TF-IDF) y modelos de scikit-learn, y lo expone con una API (FastAPI) y una app web (React).

## Requisitos
- Python 3.11 o superior
- Node.js 20.19 o superior (para el frontend)
- Git

## Dataset
| | |
|---|---|
| Nombre | Peruvian Food Reviews |
| Origen | Kaggle (autor: `lazaro97`): https://www.kaggle.com/datasets/lazaro97/peruvian-food-reviews |
| Licencia | No especificada en Kaggle; uso académico|
| Fecha de obtención | 28/10/2026 |
| Tamaño | `reviews.csv`, 159 MB (1 258 435 filas) y `restaurants.csv`, 1,5 MB |

Los archivos originales no se suben al repo (superan el límite de GitHub), por eso `data/raw/` está en `.gitignore`.

1. Entra a la página de Kaggle (hace falta una cuenta gratuita) y pulsa **Download**.
2. Descomprime el zip y copia `data/data/reviews.csv` y `data/data/restaurants.csv` a `data/raw/`.

> La muestra procesada (`data/processed/`) y el catálogo de restaurantes sí están en el repo, así que la API y el frontend funcionan sin el dataset original. Solo hace falta para regenerar los datos desde cero.

## Instalación

```bash
git clone https://github.com/pauldev-ux/analisis-sentimiento-resenas.git
cd analisis-sentimiento-resenas

python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python -m spacy download es_core_news_sm

cd frontend
npm install
cd ..
```

## Entrenar el modelo (un solo comando)

```bash
python -m src.models.train                 # desde el CSV crudo (necesita data/raw/reviews.csv)
python -m src.models.train --sin-preparar  # reutiliza data/processed (no necesita el dataset original)
```

Prepara el dataset (limpieza, etiquetas, balanceo y split 80/20), aplica el NLP (stemming + unigramas y bigramas), entrena Naive Bayes y Regresión Logística, y deja:

- `models/modelo.joblib`: pipeline completo (`preprocesamiento → TF-IDF → regresión logística`); recibe texto crudo.
- `models/metricas.json`: métricas en test de cada modelo y la configuración usada. Lo sirve el endpoint `/metrics`.

Ambos se regeneran con el comando y no se suben a git. **Hay que entrenar antes de levantar la API**; si no, la API usa un modelo de prueba.

Los hiperparámetros se buscan en el notebook (`notebooks/eda_y_experimentos.ipynb`, secciones 2.6 y 3.2) y `src/models/train.py` los usa como constantes (`C`, `ALPHA`, `MIN_DF`, `MAX_DF`).

## Levantar el sistema

Dos terminales, con el entorno virtual activado:

```bash
# Terminal 1 – API (http://127.0.0.1:8000, documentación en /docs)
uvicorn api.main:app --reload

# Terminal 2 – Frontend (http://localhost:5173)
cd frontend
npm run dev
```

## Asistente de reseñas (agente de IA)

Proyecto final individual de Paul Moreno. Versión base: tag `entrega-final` (primer parcial, trabajo grupal), commit `ac38de8c8fb56eaee7e802db3961102a2e9a7583`. Los commits posteriores a ese tag corresponden al agente.

Informe técnico (caso de uso, diagrama, patrones, límites y matriz de pruebas): [docs/informe_agente.md](docs/informe_agente.md).

Agente para dueños de restaurantes (pestaña **Asistente** del frontend o `POST /agente`): propone respuestas a reseñas usando el modelo del primer parcial, con aprobación humana, y resume cómo perciben los clientes un restaurante. Usa Gemini y los patrones Router y especialistas, Tool use y Human in the loop.

Configuración: copia `.env.example` a `.env` y completa `GEMINI_API_KEY` (el resto tiene valores por defecto). Cada ejecución se registra en `logs/agente.jsonl`.

## Pruebas

```bash
python -m pytest
```

### Casos de prueba del agente (con Gemini real)

`scripts/casos_prueba.py` ejecuta los 5 casos del enunciado contra `POST /agente` y guarda la evidencia en `docs/pruebas/` (`caso_1.json` … `caso_5.json` y `matriz.md`). Requiere `GEMINI_API_KEY` en `.env`.

El caso 5 simula que el servicio de predicción está caído sin apagar la API: envía `simular_api_caida: true` y las herramientas de esa solicitud usan una URL inválida. Esta opción solo funciona si la API se levanta con `MODO_PRUEBAS=1` (si no, responde 403); no la actives fuera de pruebas.

```bash
# Terminal 1 – API en modo pruebas
MODO_PRUEBAS=1 uvicorn api.main:app            # PowerShell: $env:MODO_PRUEBAS="1"; uvicorn api.main:app

# Terminal 2 – casos de prueba
python scripts/casos_prueba.py
```

Al final imprime una tabla con OK/FALLO por caso. Gemini puede tardar o estar saturado; si un caso falla por eso, el JSON del caso lo indica en `problemas` y en los errores observados.

## Endpoints de la API

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/health` | Estado del servicio y modelo cargado |
| POST | `/preprocess` | Texto en cada paso del NLP |
| POST | `/predict` | Clase y probabilidad de una reseña |
| POST | `/predict/batch` | Clasifica un archivo `.txt` o `.csv` |
| GET | `/metrics` | Métricas y comparación de modelos |
| GET | `/restaurantes` | Restaurantes con el sentimiento de sus reseñas (filtros `buscar` y `distrito`) |
| GET | `/restaurantes/distritos` | Distritos disponibles |
| GET | `/restaurantes/{id}` | Detalle de un restaurante con sus reseñas |
| POST | `/agente` | Asistente: mensaje (+ historial opcional) → ruta, respuesta y eventos |
| POST | `/agente/decision` | Aprobar, editar o rechazar un borrador pendiente |
| GET | `/agente/registro/{id}` | Ejecución registrada con sus eventos y la decisión |

## Estructura
```
data/raw/          dataset original (ignorado por git)
data/processed/    muestra limpia, split train/test y catálogo de restaurantes
notebooks/         EDA y experimentos
src/data/          preparación de datos y catálogo de restaurantes
src/nlp/           preprocesamiento de texto
src/models/        clasificadores y entrenamiento
models/            modelo entrenado y métricas (se generan con train.py)
api/               backend FastAPI
frontend/          app web React + Vite
tests/             pruebas de la API
docs/              informe técnico
```

