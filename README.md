# natural-language-jacob

Proyecto de **Fundamentos del Procesamiento de Lenguaje Natural** (2026-27):
análisis de sentimiento y generación de reseñas de Steam.

Autores: Mikel Albisu de la Fuente, Aimar Arriaga Markaida.

## Entregas

| Entrega | Cuaderno | Contenido |
|---|---|---|
| E2 | `notebooks/E2_procesamiento_datos.ipynb` | Pipeline de datos: filtrado a inglés, tokenización, TF-IDF, Word2Vec (Google News y propio), análisis OOV y CSVs finales. |
| E3 | `notebooks/E3_primera_iteracion.ipynb` | Primera iteración: VADER, regresión logística, Naive Bayes y TextCNN (max-pooling y atención) sobre embeddings. |
| E4 | `notebooks/E4_entrega_final.ipynb` | Segunda iteración: DistilBERT (congelado y fine-tuning), BiGRU, matrices de atención y GPT-2 para generación. |

## Estructura

```
notebooks/     cuadernos de E2, E3 y E4
helpers.py     utilidades de E2 (tokenización y conteo)
e3_helpers.py  código de E3 (datos, partición, modelos shallow, TextCNN)
e4_helpers.py  código de E4 (DistilBERT, BiGRU, GPT-2, visualización)
run_full.py    ejecuta en secuencia los experimentos pesados de E4
requirements.txt
```

## Datos y modelos

No se incluyen (el proyecto completo ocupa ~31 GB). Los datos de partida son dos
corpus públicos de Kaggle: `najzeko/steam-reviews-2021` y
`akashunikaggle/steam-game-reviews-of-743-games` (ficheros
`steam_reviews.csv` y `steam_game_reviews_730945.csv` en `data/raw/`). Los
derivados se reconstruyen ejecutando el cuaderno de E2; los modelos
preentrenados se descargan de HuggingFace y el Word2Vec de Google News.

## Ejecución

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt   # torch desde el índice oficial (CUDA/ROCm/CPU)

jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 notebooks/E2_procesamiento_datos.ipynb
# idem con E3 y E4, en ese orden
```

`E4_SMOKE=1` ejecuta una prueba rápida de E4 con 20 000 reseñas. `run_full.py`
lanza los experimentos pesados de E4 en secuencia.

Las celdas pesadas son idempotentes: si el artefacto ya existe en
`data/processed/` se saltan.

## Reproducibilidad

- Semilla fija (`SEED = 42`) en NumPy y PyTorch.
- Partición estratificada 70/15/15 por etiqueta, compartida por E3 y E4.
- Umbral de decisión fijo 0,5 en todos los modelos; en los modelos profundos se
  guarda además el umbral elegido en validación como métrica secundaria.
