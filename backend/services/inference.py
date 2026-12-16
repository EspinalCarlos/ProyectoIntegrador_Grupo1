import json
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torchvision import transforms

from timm.data import create_transform
from peft import (
    get_peft_model_state_dict,
    set_peft_model_state_dict
)
from safetensors.torch import load_file

from backend.services.ud7_transfer_lora import build_classifier
from backend.services.ud8_latent_vae import ConvVAE
from backend.services.ud9_sequences import RULRegressor


# CONFIGURACION GENERAL

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "models" / "checkpoints"
RESULTS = ROOT / "experiments" / "results"

DEVICE = torch.device("cpu")


def preparar_imagen(imagen):

    if isinstance(imagen, (str, Path)):

        with Image.open(imagen) as archivo:
            imagen = archivo.convert("RGB")

    elif isinstance(imagen, np.ndarray):

        imagen = Image.fromarray(imagen)

    return imagen.convert("RGB")


# UD7 - TRANSFER LEARNING Y LORA

@lru_cache(maxsize=2)
def cargar_ud7(variante):

    with open(
        RESULTS / f"ud7_{variante}" / "metrics.json"
    ) as archivo:

        metricas = json.load(archivo)

    clases = metricas["classes"]

    if variante == "transfer":

        checkpoint = torch.load(
            CHECKPOINTS / "ud7_transfer.pt",
            map_location=DEVICE,
            weights_only=True
        )

        clases = checkpoint["classes"]

        modelo = build_classifier(
            len(clases),
            "transfer",
            pretrained=False
        )

        modelo.load_state_dict(
            checkpoint["state"]
        )

    elif variante == "lora":

        modelo = build_classifier(
            len(clases),
            "lora",
            pretrained=True
        )

        ruta = (
            CHECKPOINTS / "ud7_lora"
            / "adapter_model.safetensors"
        )

        pesos = load_file(str(ruta))

        esperados = get_peft_model_state_dict(modelo)

        if set(pesos) != set(esperados):
            raise ValueError(
                "Los pesos LoRA no coinciden con la arquitectura"
            )

        set_peft_model_state_dict(
            modelo,
            pesos
        )

    else:

        raise ValueError("Variante no valida")

    modelo.to(DEVICE)
    modelo.eval()

    transformacion = create_transform(
        **metricas["transform"],
        is_training=False
    )

    return modelo, clases, transformacion


def run_ud7(imagen, variante="transfer"):

    modelo, clases, transformacion = cargar_ud7(
        variante
    )

    imagen = preparar_imagen(imagen)

    entrada = transformacion(imagen)
    entrada = entrada.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        logits = modelo(entrada)

        probabilidades = torch.softmax(
            logits, dim=1
        )[0].cpu().numpy()

    indice = int(np.argmax(probabilidades))
    clase = clases[indice]

    return {
        "unidad": "UD7",
        "modelo": (
            "ViT Transfer Learning"
            if variante == "transfer"
            else "ViT LoRA"
        ),
        "estado": "OK",
        "clase": clase,
        "confianza": float(
            probabilidades[indice]
        ),
        "defectuosa": clase != "good",
        "probabilidades": {
            nombre: float(probabilidad)
            for nombre, probabilidad
            in zip(clases, probabilidades)
        }
    }


def run_ud7_transfer(imagen):

    return run_ud7(
        imagen,
        variante="transfer"
    )


def run_ud7_lora(imagen):

    return run_ud7(
        imagen,
        variante="lora"
    )


# UD8 - DETECCION DE ANOMALIAS CON VAE

@lru_cache(maxsize=1)
def cargar_vae():

    checkpoint = torch.load(
        CHECKPOINTS / "ud8_vae.pt",
        map_location=DEVICE,
        weights_only=True
    )

    modelo = ConvVAE(
        latent_dim=checkpoint["latent_dim"]
    )

    modelo.load_state_dict(checkpoint["state"])
    modelo.to(DEVICE)
    modelo.eval()

    with open(
        RESULTS / "ud8_vae" / "metrics.json"
    ) as archivo:

        metricas = json.load(archivo)

    return modelo, checkpoint, metricas


def run_ud8_vae(imagen):

    modelo, checkpoint, metricas = cargar_vae()

    imagen = preparar_imagen(imagen)

    size = checkpoint["image_size"]

    transformacion = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor()
    ])

    entrada = transformacion(imagen)
    entrada = entrada.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        reconstruccion, _, _ = modelo(entrada)

        error = (
            (entrada - reconstruccion)
            .square()
            .mean()
            .item()
        )

    umbral = float(metricas["threshold"])
    anomalia = error > umbral

    imagen_reconstruida = (
        reconstruccion[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        * 255
    ).clip(0, 255).astype(np.uint8)

    return {
        "unidad": "UD8",
        "modelo": "ConvVAE",
        "estado": "OK",
        "error_reconstruccion": error,
        "umbral": umbral,
        "anomalia": anomalia,
        "diagnostico": (
            "Pieza anomala" if anomalia
            else "Pieza normal"
        ),
        "reconstruccion": imagen_reconstruida.tolist()
    }


# UD9 - MODELOS SECUENCIALES RNN, LSTM Y GRU

@lru_cache(maxsize=3)
def cargar_modelo_rul(arquitectura):

    checkpoint = torch.load(
        CHECKPOINTS / f"ud9_{arquitectura}.pt",
        map_location=DEVICE,
        weights_only=True
    )

    modelo = RULRegressor(
        feature_count=len(checkpoint["features"]),
        architecture=checkpoint["architecture"],
        hidden_size=checkpoint["hidden_size"]
    )

    modelo.load_state_dict(checkpoint["state"])
    modelo.to(DEVICE)
    modelo.eval()

    return modelo, checkpoint


def run_ud9_seq(
    archivo_csv,
    arquitectura="rnn",
    motor=None,
    normalizado=True
):

    arquitectura = arquitectura.lower()

    if arquitectura not in ["rnn", "lstm", "gru"]:

        raise ValueError("Modelo no valido")

    modelo, checkpoint = cargar_modelo_rul(
        arquitectura
    )

    datos = pd.read_csv(archivo_csv)

    features = checkpoint["features"]
    ventana = checkpoint["window"]

    columnas = ["unidad", "ciclo"] + features

    faltantes = [
        c for c in columnas
        if c not in datos.columns
    ]

    if faltantes:

        raise ValueError(
            f"Columnas faltantes: {faltantes}"
        )

    if datos.empty:

        raise ValueError(
            "El archivo CSV esta vacio"
        )

    if motor is None:

        motor = datos["unidad"].iloc[0]

    datos = datos[
        datos["unidad"] == motor
    ].sort_values("ciclo").copy()

    if len(datos) < ventana:

        raise ValueError(
            f"Se necesitan al menos {ventana} ciclos"
        )

    ciclos = datos["ciclo"].to_numpy()

    if (np.diff(ciclos) != 1).any():

        raise ValueError(
            "Los ciclos deben ser consecutivos"
        )

    # NORMALIZACION DE LOS SENSORES

    if not normalizado:

        ruta_scaler = (
            ROOT / "data" / "cmapss"
            / "scaler_cmapss.json"
        )

        with open(ruta_scaler) as archivo:

            scaler = json.load(archivo)

        for columna in features:

            datos[columna] = (
                datos[columna]
                - scaler["media"][columna]
            ) / scaler["desviacion"][columna]

    valores = datos[features].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(valores).all():

        raise ValueError("Datos no validos")

    # CREACION DE VENTANAS TEMPORALES

    ventanas = []

    for i in range(ventana - 1, len(valores)):

        ventanas.append(
            valores[i - ventana + 1:i + 1]
        )

    entrada = torch.from_numpy(
        np.stack(ventanas)
    ).to(DEVICE)

    # PREDICCION DE VIDA UTIL RESTANTE

    with torch.inference_mode():

        predicciones = modelo(entrada)

        predicciones = predicciones.clamp(0, 125)

        predicciones = predicciones.cpu().numpy()

    return {
        "unidad": "UD9",
        "modelo": arquitectura.upper(),
        "estado": "OK",
        "motor": int(motor),
        "rul": float(predicciones[-1]),
        "ciclos": ciclos[ventana - 1:].tolist(),
        "predicciones": predicciones.tolist(),
        "rul_real": (
            datos["RUL"].iloc[ventana - 1:].tolist()
            if "RUL" in datos.columns
            else None
        )
    }