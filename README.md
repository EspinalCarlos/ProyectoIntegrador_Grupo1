# IndustrialPredict AI — Proyecto Final RNAP (Equipo 1)

Sistema de Deep Learning para el **diagnóstico predictivo de maquinaria y defectos industriales**, organizado en una arquitectura de 3 capas (UD6–UD10). Combina:

- **Inspección visual** de defectos superficiales con imágenes de MVTec AD (`bottle`, `metal_nut` y `screw`; 13 clases).
- **Predicción de vida útil remanente (RUL)** de motores turbofan a partir de los sensores de NASA C-MAPSS FD001.
- **Fusión tardía** de ambas ramas en un índice de alerta de mantenimiento.

> Prototipo académico. Las predicciones pueden contener errores y no sustituyen una inspección industrial real.

**Video de respaldo (demo sin cortes):** <https://drive.google.com/file/d/1ubjbYHKuK5YFeAODkjeRee8S9DyQGHBv/view?usp=sharing> · detalle en [`docs/video_respaldo.md`](docs/video_respaldo.md)

## Estructura del repositorio (3 capas)

| Capa | Carpeta | Contenido |
|---|---|---|
| 1 · Datos y persistencia | `data/` | `get_data.py`, `manifest.csv` (fuente, licencia y SHA-256 por archivo), splits de MVTec y C-MAPSS, `scaler_cmapss.json`, `audit_split.txt` |
| | `models/checkpoints/` | Pesos entrenados: `ud6_cnn.pt`, `ud7_transfer.pt`, `ud7_lora/` (adaptador PEFT), `ud8_vae.pt`, `ud9_{rnn,lstm,gru}.pt` |
| 2 · Lógica Deep Learning | `backend/services/` | Un servicio por unidad: `ud6_cnn.py` (CNN + Grad-CAM), `ud7_transfer_lora.py`, `ud8_latent_vae.py`, `ud9_sequences.py`, `inference.py` y `fusion.py` |
| | `backend/pipeline.py` | Orquestador `RNAPBackendService`, que devuelve un DTO (diccionario JSON) con todos los resultados |
| | `backend/validators.py` | Validación de imágenes, CSV y modelos seleccionados |
| | `experiments/` | Scripts de entrenamiento `train_ud6.py`–`train_ud9.py`, curvas, Grad-CAM, t-SNE y `ablation_summary.csv` |
| 3 · Presentación | `frontend/app_gradio.py` | Interfaz Gradio. Solo se comunica con `RNAPBackendService`: no carga checkpoints ni entrena. |
| | `docs/` | Documento del Hito 1 y manuales |

## Instalación

Requiere Python 3.10 o 3.11.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# PyTorch solo CPU (más liviano); omitir esta línea si se usa GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`requirements.txt` fija `gradio==4.44.1` junto con `fastapi==0.115.6`. Con versiones más nuevas de fastapi/starlette, la interfaz falla al abrirse con `TypeError: unhashable type: 'dict'`.

## Datos

Los datos ya vienen en `data/` (unos 173 MB, por debajo del límite de 300 MB). Para regenerarlos desde las fuentes abiertas:

```bash
python data/get_data.py         # genera manifest.csv y audit_split.txt
python data/verificar_split.py   # verifica splits y SEED → data/verificacion_checkpoint3.txt
```

- **MVTec AD** (CC BY-NC-SA 4.0): split estratificado train/val/test, con cero imágenes duplicadas entre particiones (verificado por hash).
- **NASA C-MAPSS FD001** (dominio público): partición cronológica estricta por motor (70/15/15 de los ciclos, en orden). El scaler se ajusta solo con train y el RUL se limita a 125 ciclos.
- `SEED = 42` en todo el proyecto.

## Entrenamiento

Desde la raíz del repositorio:

```bash
python -m experiments.train_ud6 --epocas 100 --batch 16
python -m experiments.train_ud7 --epochs 12 --batch 16
python -m experiments.train_ud8 --epochs 30 --batch 16
python -m experiments.train_ud9 --epochs 25 --batch 64
```

Cada script guarda sus pesos en `models/checkpoints/` y sus métricas y figuras en `experiments/results/<modelo>/` (UD6 las guarda en `experiments/figures/`).

## Ejecutar la aplicación

**Ejecutar desde la raíz del repositorio y como módulo:**

```bash
python -m frontend.app_gradio
```

Se abre en <http://127.0.0.1:7860>. No funciona como `python frontend/app_gradio.py`: en ese caso Python no encuentra el paquete `backend`.

- **Primera ejecución:** el modelo LoRA descarga el backbone ViT-Small desde Hugging Face (unos 85 MB), así que necesita internet. Después queda en caché y funciona sin conexión. **Antes de la defensa, ejecutar la app una vez con internet.**
- **Entradas de ejemplo:**
  - imagen: cualquiera de `data/mvtec/test/<clase>/`;
  - CSV: `data/cmapss/test.csv`, con la casilla "CSV previamente normalizado" activada.
  - Si el campo de motor queda vacío, se usa el primer motor del CSV.
- Con imagen y CSV a la vez se calcula la **fusión tardía**: riesgo = 0.55 · (1 − P(good)) + 0.45 · (1 − RUL/125). El resultado se clasifica como bajo, moderado, alto o crítico (crítico ≥ 0.75).

## Resultados (conjunto de test)

Tabla completa en [`experiments/ablation_summary.csv`](experiments/ablation_summary.csv).

| Unidad | Modelo | % parámetros entrenables | s/época | Métrica principal |
|---|---|---|---|---|
| UD6 | CNN propia | 100 % (0.70 M) | 2.16 | Macro-F1 0.481 |
| UD7 | ViT-Small full fine-tuning | 100 % (21.7 M) | 11.33 | Macro-F1 0.658 |
| UD7 | ViT-Small + LoRA | 0.70 % (152 K) | 10.79 | Macro-F1 0.381 |
| UD8 | ConvVAE (anomalías) | 100 % (284 K) | 1.78 | AUROC 0.548 |
| UD9 | RNN | 100 % (3.3 K) | 0.62 | RMSE 27.1 ciclos |
| UD9 | LSTM | 100 % (12.9 K) | 0.65 | RMSE 34.3 ciclos |
| UD9 | GRU | 100 % (9.7 K) | 0.62 | RMSE 32.9 ciclos |

UD7–UD9 se entrenaron en Google Colab. UD6 se entrenó por separado, con imágenes de 128 px en lugar de 224 px, así que su tiempo por época no es directamente comparable con el de UD7.

## Fuentes de datos

- MVTec AD — Bergmann et al. (2019). <https://www.mvtec.com/company/research/datasets/mvtec-ad> (CC BY-NC-SA 4.0)
- NASA C-MAPSS — Saxena et al. (2008). NASA Prognostics Data Repository (dominio público)
