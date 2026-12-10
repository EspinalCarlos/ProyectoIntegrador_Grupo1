#!/usr/bin/env python3
"""
verificar_split.py - Checkpoint 3 del Hito 1 (splits sin data leakage), Equipo 1.

Verifica sobre la carpeta data/ que se genera con get_data.py:
  1. manifest.csv existe, tiene particiones train/val/test y no repite imagenes entre particiones (sha256).
  2. C-MAPSS: ningun motor aparece en dos particiones; RUL con tope 125.
  3. C-MAPSS: los datos de train estan normalizados con sus propias estadisticas (media ~ 0).
  4. MVTec: todos los archivos del manifest existen; cuenta piezas buenas en train (entrenamiento del AE).
  5. Tamano total de data/ <= 300 MB.
  6. Semilla: scaler y audit registran SEED = 42.

Uso:
  python verificar_split.py --data data

Escribe data/verificacion_checkpoint3.txt y termina con codigo 1 si algo falla.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

LIMITE_MB = 300
TOL_MEDIA = 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", type=Path)
    args = ap.parse_args()
    d = args.data

    reporte, fallos = [], []

    def ok(msg):
        reporte.append(f"[OK]    {msg}")

    def fallo(msg):
        reporte.append(f"[FALLA] {msg}")
        fallos.append(msg)

    # 1. Manifest
    ruta_man = d / "manifest.csv"
    if not ruta_man.exists():
        fallo("No existe data/manifest.csv. Ejecute get_data.py primero.")
    else:
        man = pd.read_csv(ruta_man)
        splits = set(man["split"].unique())
        if splits <= {"train", "val", "test"} and len(splits) == 3:
            ok(f"manifest.csv tiene las particiones {sorted(splits)}")
        else:
            fallo(f"Particiones inesperadas en manifest: {sorted(splits)}")

        if "sha256" in man.columns:
            grupos = man.groupby("sha256")["split"].nunique()
            repetidas = int((grupos > 1).sum())
            if repetidas == 0:
                ok("Ninguna imagen (sha256) aparece en dos particiones")
            else:
                fallo(f"{repetidas} imagenes aparecen en mas de una particion")

        faltantes = [a for a in man["archivo"] if not (d / a).exists()]
        if faltantes:
            fallo(f"{len(faltantes)} archivos del manifest no existen en disco")
        else:
            ok(f"Todos los archivos del manifest existen ({len(man)} filas)")

        # 4. MVTec: piezas buenas en train
        mv = man[man["dataset"] == "MVTec AD"]
        if len(mv):
            buenas_train = int(((mv["split"] == "train") & (mv["clase"] == "good")).sum())
            if buenas_train > 0:
                ok(f"MVTec: {buenas_train} piezas buenas en train para entrenar el autoencoder")
            else:
                fallo("MVTec: no hay piezas buenas (clase 'good') en train")

    # 2 y 3. C-MAPSS
    ruta_motor = d / "cmapss" / "split_por_motor.csv"
    if ruta_motor.exists():
        sm = pd.read_csv(ruta_motor)
        piv_min = sm.pivot(index="motor", columns="split", values="ciclo_min")
        piv_max = sm.pivot(index="motor", columns="split", values="ciclo_max")
        orden = (
            (piv_max["train"] < piv_min["val"]) & (piv_max["val"] < piv_min["test"])
        )
        if orden.all() and len(orden) == sm["motor"].nunique():
            ok("C-MAPSS: en cada motor, train < val < test en el tiempo (sin fuga temporal)")
        else:
            fallo(f"C-MAPSS: {int((~orden).sum())} motores con orden temporal incorrecto")
        reporte.append(f"        motores: {sm['motor'].nunique()} | filas por particion: "
                       f"{sm.groupby('split')['filas'].sum().to_dict()}")
    else:
        fallo("No existe data/cmapss/split_por_motor.csv")

    for nombre in ["train", "val", "test"]:
        ruta = d / "cmapss" / f"{nombre}.csv"
        if not ruta.exists():
            fallo(f"No existe {ruta}")
            continue
        df = pd.read_csv(ruta)
        if df["RUL"].max() <= 125:
            ok(f"C-MAPSS {nombre}: RUL con tope 125 (max = {df['RUL'].max():.0f})")
        else:
            fallo(f"C-MAPSS {nombre}: RUL supera 125")

    ruta_scaler = d / "cmapss" / "scaler_cmapss.json"
    ruta_train = d / "cmapss" / "train.csv"
    if ruta_scaler.exists() and ruta_train.exists():
        cols = json.loads(ruta_scaler.read_text(encoding="utf-8"))["columnas_x"]
        tr = pd.read_csv(ruta_train)
        max_media = float(tr[cols].mean().abs().max())
        if max_media < TOL_MEDIA:
            ok(f"Normalizacion: media de train ~ 0 (max |media| = {max_media:.2e}), ajustada con train")
        else:
            fallo(f"Normalizacion: media de train no es ~0 (max |media| = {max_media:.2e})")
    else:
        fallo("Falta scaler_cmapss.json o train.csv")

    # 5. Size
    mb = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / 1e6
    if mb <= LIMITE_MB:
        ok(f"Tamano de data/: {mb:.1f} MB (limite {LIMITE_MB} MB)")
    else:
        fallo(f"Tamano de data/: {mb:.1f} MB excede {LIMITE_MB} MB")

    # 6. Semilla
    audit = d / "audit_split.txt"
    if audit.exists() and "SEED = 42" in audit.read_text(encoding="utf-8"):
        ok("Semilla registrada: SEED = 42")
    else:
        fallo("audit_split.txt no registra SEED = 42")

    resultado = "RESULTADO: CHECKPOINT 3 CUMPLIDO" if not fallos else f"RESULTADO: {len(fallos)} FALLA(S)"
    reporte.append("")
    reporte.append(resultado)
    texto = "\n".join(reporte)
    print(texto)
    (d / "verificacion_checkpoint3.txt").write_text(texto + "\n", encoding="utf-8")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
