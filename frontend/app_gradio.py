from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from PIL import Image
from matplotlib import colormaps
from matplotlib.figure import Figure

from backend.pipeline import RNAPBackendService


# CONFIGURACION GENERAL

ROOT = Path(__file__).resolve().parents[1]

backend = RNAPBackendService()


# TABLA DE ABLACION

def cargar_ablacion():

    ruta = ROOT / "experiments" / "ablation_summary.csv"

    if not ruta.exists():
        return pd.DataFrame()

    datos = pd.read_csv(ruta)

    return datos.round(4)


# VISUALIZACION GRAD-CAM

def generar_gradcam(imagen, resultado):

    if imagen is None or not resultado:
        return None

    if "gradcam" not in resultado:
        return None

    with Image.open(imagen) as archivo:

        original = archivo.convert("RGB")
        original = original.resize((320, 320))

    mapa = np.asarray(
        resultado["gradcam"],
        dtype=np.float32
    )

    mapa = np.clip(mapa, 0, 1)

    mapa = Image.fromarray(
        (mapa * 255).astype(np.uint8)
    )

    mapa = mapa.resize(
        (320, 320),
        Image.BILINEAR
    )

    valores = np.asarray(mapa) / 255.0

    colores = colormaps["jet"](valores)

    colores = (
        colores[:, :, :3] * 255
    ).astype(np.uint8)

    calor = Image.fromarray(colores)

    return Image.blend(
        original,
        calor,
        alpha=0.40
    )


# GRAFICA DE VIDA UTIL RESTANTE

def generar_grafica_rul(resultados):

    if not resultados:
        return None

    figura = Figure(figsize=(10, 5))

    ax = figura.subplots()

    colores = {
        "rnn": "#2563eb",
        "lstm": "#ea580c",
        "gru": "#16a34a"
    }

    real_mostrado = False

    for nombre, resultado in resultados.items():

        ax.plot(
            resultado["ciclos"],
            resultado["predicciones"],
            label=nombre.upper(),
            color=colores[nombre],
            linewidth=2
        )

        if (
            resultado["rul_real"] is not None
            and not real_mostrado
        ):

            ax.plot(
                resultado["ciclos"],
                resultado["rul_real"],
                label="RUL real",
                color="#dc2626",
                linestyle="--",
                linewidth=2
            )

            real_mostrado = True

    ax.set_title(
        "Prediccion de vida util restante"
    )

    ax.set_xlabel("Ciclos del motor")
    ax.set_ylabel("RUL estimado")

    ax.grid(alpha=0.25)
    ax.legend()

    figura.tight_layout()

    return figura


# TABLA DE CLASIFICACION VISUAL

def generar_tabla_visual(resultado):

    filas = []

    cnn = resultado["ud6_cnn"]

    if cnn and cnn.get("estado") == "OK":

        filas.append([
            "CNN propia",
            cnn["clase_pred"],
            round(cnn["prob"] * 100, 2)
        ])

    for clave, nombre in [
        ("ud7_transfer", "Transfer Learning"),
        ("ud7_lora", "LoRA")
    ]:

        modelo = resultado[clave]

        if modelo:

            filas.append([
                nombre,
                modelo["clase"],
                round(
                    modelo["confianza"] * 100,
                    2
                )
            ])

    return pd.DataFrame(
        filas,
        columns=[
            "Modelo",
            "Clase predicha",
            "Confianza (%)"
        ]
    )


# TABLA DE RESULTADOS RUL

def generar_tabla_rul(resultados):

    filas = []

    for nombre, resultado in resultados.items():

        filas.append([
            nombre.upper(),
            resultado["motor"],
            round(resultado["rul"], 2)
        ])

    return pd.DataFrame(
        filas,
        columns=[
            "Modelo",
            "Motor",
            "RUL estimado"
        ]
    )


# DIAGNOSTICO PRINCIPAL

def ejecutar_diagnostico(
    imagen,
    archivo_csv,
    motor,
    normalizado,
    modelo_visual,
    modelo_secuencial
):

    if imagen is None and archivo_csv is None:

        raise gr.Error(
            "Debes cargar una imagen o un CSV."
        )

    try:

        resultado = backend.predict_multimodal(
            image_tensor=imagen,
            seq_window=archivo_csv,
            motor=int(motor),
            normalizado=normalizado,
            modelo_visual=modelo_visual,
            modelo_secuencial=modelo_secuencial
        )

        fusion = resultado["fusion_tardia"]

        if fusion["estado"] == "OK":

            resumen = f"""
## Diagnóstico integrado

**Nivel de riesgo:** {fusion["nivel_riesgo"]}

**Índice combinado:** {fusion["score_combinado"] * 100:.2f}%

**Riesgo visual:** {fusion["riesgo_visual"] * 100:.2f}%

**Riesgo secuencial:** {fusion["riesgo_secuencial"] * 100:.2f}%

**Alerta crítica:** {"Sí" if fusion["alerta_critica"] else "No"}

**Recomendación:** {fusion["recomendacion"]}

> Índice experimental de apoyo académico.
> No constituye una certificación de seguridad.
"""

        else:

            resumen = """
## Diagnóstico individual

El análisis se realizó correctamente.

Para generar el diagnóstico combinado,
carga una imagen y un archivo CSV.
"""

        tabla_visual = generar_tabla_visual(
            resultado
        )

        gradcam = generar_gradcam(
            imagen,
            resultado["ud6_cnn"]
        )

        vae = resultado["ud8_latent_vae"]

        reconstruccion = None

        informacion_vae = "Sin imagen analizada."

        if vae:

            reconstruccion = np.asarray(
                vae["reconstruccion"],
                dtype=np.uint8
            )

            informacion_vae = f"""
### Resultado del VAE

**Diagnóstico:** {vae["diagnostico"]}

**Error de reconstrucción:**
{vae["error_reconstruccion"]:.6f}

**Umbral de anomalía:**
{vae["umbral"]:.6f}
"""

        secuencias = resultado["ud9_sequences"]

        tabla_rul = generar_tabla_rul(
            secuencias
        )

        grafica_rul = generar_grafica_rul(
            secuencias
        )

        return (
            resumen,
            tabla_visual,
            gradcam,
            reconstruccion,
            informacion_vae,
            tabla_rul,
            grafica_rul
        )

    except Exception as error:

        raise gr.Error(str(error))


# DISENO DE LA INTERFAZ

CSS = """
.gradio-container {
    max-width: 1450px !important;
    margin: auto !important;
}

#encabezado {
    background: #10243b;
    color: white;
    padding: 28px;
    border-radius: 14px;
    margin-bottom: 15px;
}

#encabezado h1 {
    color: white !important;
    font-size: 32px;
}

#encabezado p {
    color: #cbd5e1 !important;
}

#diagnostico {
    padding: 18px;
    border-radius: 12px;
}

footer {
    display: none !important;
}
"""


# APLICACION GRADIO

with gr.Blocks(
    title="IndustrialPredict AI",
    theme=gr.themes.Soft(),
    css=CSS
) as demo:

    gr.Markdown(
        """
# IndustrialPredict AI

Sistema inteligente de diagnóstico predictivo
de maquinaria y defectos industriales.

UNITEC | Sistemas Inteligentes | Equipo 1
""",
        elem_id="encabezado"
    )

    with gr.Tab("Diagnóstico industrial"):

        with gr.Row():

            with gr.Column(scale=1):

                gr.Markdown("## Datos de entrada")

                imagen = gr.Image(
                    label="Imagen de la pieza industrial",
                    type="filepath"
                )

                archivo_csv = gr.File(
                    label="Archivo CSV de sensores",
                    file_types=[".csv"],
                    type="filepath"
                )

                motor = gr.Number(
                    label="Número de motor",
                    value=1,
                    precision=0
                )

                normalizado = gr.Checkbox(
                    label="CSV previamente normalizado",
                    value=True,
                    info=(
                        "Actívalo para los archivos "
                        "C-MAPSS del repositorio."
                    )
                )

                modelo_visual = gr.Dropdown(
                    choices=["transfer", "lora"],
                    value="transfer",
                    label="Modelo visual para fusión"
                )

                modelo_secuencial = gr.Dropdown(
                    choices=["rnn", "lstm", "gru"],
                    value="rnn",
                    label="Modelo secuencial para fusión"
                )

                boton = gr.Button(
                    "Ejecutar diagnóstico",
                    variant="primary"
                )

            with gr.Column(scale=2):

                resumen = gr.Markdown(
                    "Carga los datos para comenzar.",
                    elem_id="diagnostico"
                )

                tabla_visual = gr.Dataframe(
                    label="Comparación de clasificación",
                    interactive=False
                )

                with gr.Row():

                    gradcam = gr.Image(
                        label="Mapa Grad-CAM",
                        interactive=False
                    )

                    reconstruccion = gr.Image(
                        label="Reconstrucción VAE",
                        interactive=False
                    )

                informacion_vae = gr.Markdown(
                    "Sin análisis de anomalías."
                )

                tabla_rul = gr.Dataframe(
                    label="Predicciones RUL",
                    interactive=False
                )

                grafica_rul = gr.Plot(
                    label="Comparación RNN, LSTM y GRU"
                )

    with gr.Tab("Evaluación de modelos"):

        gr.Markdown(
            """
## Estudio de ablación

Comparación de los resultados registrados
durante el entrenamiento y evaluación
de los siete modelos del proyecto.
"""
        )

        gr.Dataframe(
            value=cargar_ablacion(),
            interactive=False,
            label="Tabla de ablación"
        )

    with gr.Tab("Información del sistema"):

        gr.Markdown(
            """
## Arquitectura de tres capas

### Capa 1 — Datos

- MVTec AD.
- NASA C-MAPSS FD001.
- Particiones de entrenamiento,
  validación y pruebas.

### Capa 2 — Lógica

- UD6: CNN propia y Grad-CAM.
- UD7: Transfer Learning y LoRA.
- UD8: Autoencoder variacional.
- UD9: RNN, LSTM y GRU.
- UD10: Orquestador RNAPBackendService
  y fusión tardía.

### Capa 3 — Presentación

Interfaz gráfica desacoplada
desarrollada con Gradio.

### Limitaciones

Sistema desarrollado con fines académicos.
Las predicciones pueden contener errores
y requieren validación antes de cualquier
aplicación industrial real.
"""
        )

    boton.click(
        fn=ejecutar_diagnostico,
        inputs=[
            imagen,
            archivo_csv,
            motor,
            normalizado,
            modelo_visual,
            modelo_secuencial
        ],
        outputs=[
            resumen,
            tabla_visual,
            gradcam,
            reconstruccion,
            informacion_vae,
            tabla_rul,
            grafica_rul
        ]
    )


if __name__ == "__main__":

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True
    )