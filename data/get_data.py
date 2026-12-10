#!/usr/bin/env python3
"""
get_data.py - Equipo 1 (Diagnostico predictivo de maquinaria), Hito 1 RNAP.

Prepara particiones reproducibles y auditadas para:
  - Vision (UD6-UD8): MVTec AD, subconjunto de categorias, clasificacion de defectos.
  - Series (UD9):     NASA C-MAPSS FD001, prediccion de RUL, particion por motor 70/15/15.

Reglas aplicadas:
  - SEED = 42.
  - Particiones antes de cualquier aumento de datos o normalizacion.
  - Normalizadores (media/desviacion) ajustados SOLO con train.
  - Limite total de datos en data/ <= 300 MB.
  - Se genera data/manifest.csv (fuente, licencia, split, hash) y data/audit_split.txt.

Uso (desde la carpeta del repositorio):
  1) Coloque los datos originales en data/raw/ con esta forma:
       data/raw/mvtec_ad/<categoria>/test/good/*.png
       data/raw/mvtec_ad/<categoria>/test/<tipo_defecto>/*.png
       data/raw/cmapss/train_FD001.txt
  2) python get_data.py --raw data/raw --out data
  3) Revise data/audit_split.txt y data/manifest.csv.
  4) Borre data/raw/ antes de comprimir el proyecto.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
LIMITE_MB = 300


FUENTES = {
    "mvtec_ad": {
        "url": "https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads",
        "licencia": "CC BY-NC-SA 4.0",
    },
    "cmapss": {
        "url": "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data/resource/5224bcd1-ad61-490b-93b9-2817288accb8",
        "licencia": "Dominio publico (NASA)",
    },
}

CATEGORIAS_MVTEC = ["metal_nut", "screw", "bottle"]
MAX_IMG_POR_CLASE = 120     
RUL_CAP = 125               
COLUMNAS_CMAPSS = ["unidad", "ciclo", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
COLUMNAS_SENSORES = COLUMNAS_CMAPSS[2:]


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def tamano_total_bytes(carpeta: Path) -> int:
   
    return sum(
        p.stat().st_size
        for p in carpeta.rglob("*")
        if p.is_file() and "raw" not in p.relative_to(carpeta).parts
    )


# ---------------------------------------------------------------- MVTec AD
def preparar_mvtec(raw: Path, out: Path, max_por_clase: int):
    base = raw / "mvtec_ad"
    if not base.exists():
        raise FileNotFoundError(f"No existe {base}. Revise la estructura de data/raw/.")

    filas = []
    for cat in CATEGORIAS_MVTEC:
        carpeta_test = base / cat / "test"
        if not carpeta_test.exists():
            raise FileNotFoundError(f"Falta {carpeta_test}")
        for clase_dir in sorted(p for p in carpeta_test.iterdir() if p.is_dir()):
            for img in sorted(clase_dir.glob("*.png")):
                filas.append({"ruta_original": str(img), "categoria": cat, "clase": clase_dir.name})

    df = pd.DataFrame(filas)
    if df.empty:
        raise ValueError("No se encontraron imagenes en mvtec_ad.")

    # Limite por clase para respetar el peso total (muestreo con semilla fija).
    partes = []
    for _, grupo in df.groupby("clase"):
        partes.append(grupo.sample(n=min(len(grupo), max_por_clase), random_state=SEED))
    df = pd.concat(partes).reset_index(drop=True)

    # Particion estratificada por clase: 70 / 15 / 15.
    # Validacion previa: la estratificacion en 3 particiones necesita al menos 3 imagenes por clase.
    conteo_clases = df["clase"].value_counts()
    insuficientes = conteo_clases[conteo_clases < 3]
    if len(insuficientes):
        raise ValueError(f"Clases con menos de 3 imagenes, no se pueden estratificar: {insuficientes.to_dict()}")

    tr, tmp = train_test_split(df, test_size=0.30, stratify=df["clase"], random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp["clase"], random_state=SEED)
    particiones = {"train": tr, "val": va, "test": te}

    filas_manifest = []
    hashes_por_split = {}
    for nombre, parte in particiones.items():
        hashes_por_split[nombre] = []
        for _, fila in parte.iterrows():
            destino_dir = out / "mvtec" / nombre / fila["clase"]
            destino_dir.mkdir(parents=True, exist_ok=True)
            origen = Path(fila["ruta_original"])
            destino = destino_dir / f"{fila['categoria']}_{origen.name}"
            destino.write_bytes(origen.read_bytes())
            h = sha256(destino)
            hashes_por_split[nombre].append(h)
            filas_manifest.append({
                "archivo": str(destino.relative_to(out)),
                "dataset": "MVTec AD",
                "tarea": "clasificacion de defectos (UD6-UD8)",
                "split": nombre,
                "clase": fila["clase"],
                "categoria": fila["categoria"],
                "fuente_url": FUENTES["mvtec_ad"]["url"],
                "licencia": FUENTES["mvtec_ad"]["licencia"],
                "bytes": destino.stat().st_size,
                "sha256": h,
            })

    # Auditoria: ninguna imagen (por hash) debe aparecer en dos particiones.
    conjuntos = {k: set(v) for k, v in hashes_por_split.items()}
    cruces = (
        (conjuntos["train"] & conjuntos["val"])
        | (conjuntos["train"] & conjuntos["test"])
        | (conjuntos["val"] & conjuntos["test"])
    )
    duplicados_internos = sum(len(v) - len(set(v)) for v in hashes_por_split.values())
    if cruces:
        raise ValueError(f"Se encontraron {len(cruces)} imagenes duplicadas entre particiones.")
    if duplicados_internos:
        raise ValueError(f"Se encontraron {duplicados_internos} imagenes duplicadas dentro de una particion.")
    auditoria = [
        "MVTec: 0 imagenes duplicadas entre particiones ni dentro de cada particion (hash sha256)",
    ]
    return filas_manifest, auditoria


# ---------------------------------------------------------------- C-MAPSS
def partir_por_grupo(grupos, seed):
    rng = np.random.default_rng(seed)
    g = np.array(sorted(grupos))
    rng.shuffle(g)
    n = len(g)
    n_tr = round(0.70 * n)
    n_va = round(0.15 * n)
    return set(g[:n_tr]), set(g[n_tr:n_tr + n_va]), set(g[n_tr + n_va:])


def partir_cronologico_por_motor(df):
    """Particion cronologica estricta por motor: 70/15/15 de los ciclos de cada motor, en orden."""
    partes = {"train": [], "val": [], "test": []}
    for _, g in df.groupby("unidad"):
        g = g.sort_values("ciclo")
        n = len(g)
        i_tr = int(round(0.70 * n))
        i_va = int(round(0.85 * n))
        partes["train"].append(g.iloc[:i_tr])
        partes["val"].append(g.iloc[i_tr:i_va])
        partes["test"].append(g.iloc[i_va:])
    return {k: pd.concat(v) for k, v in partes.items()}


def preparar_cmapss(raw: Path, out: Path):
    ruta = raw / "cmapss" / "train_FD001.txt"
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}")

    df = pd.read_csv(ruta, sep=r"\s+", header=None, names=COLUMNAS_CMAPSS)
    max_ciclo = df.groupby("unidad")["ciclo"].transform("max")
    df["RUL"] = (max_ciclo - df["ciclo"]).clip(upper=RUL_CAP)

    # Particion cronologica estricta por motor (PDF, sección 1.3, regla 2).
    partes = partir_cronologico_por_motor(df)
    tr, va, te = partes["train"], partes["val"], partes["test"]
    tr_u = set(tr["unidad"].unique())
    va_u = set(va["unidad"].unique())
    te_u = set(te["unidad"].unique())

    # Solo se usan sensores con varianza > 0 en train, y estadisticas solo de train.
    # Se descartan sensores constantes (desviacion ~0 por redondeo de punto flotante).
    cols_x = [c for c in COLUMNAS_SENSORES if tr[c].std() > 1e-8]
    mu = tr[cols_x].mean()
    sigma = tr[cols_x].std()

    carpeta = out / "cmapss"
    carpeta.mkdir(parents=True, exist_ok=True)
    filas_manifest = []
    for nombre, parte in {"train": tr, "val": va, "test": te}.items():
        salida = parte[["unidad", "ciclo"] + cols_x + ["RUL"]].copy()
        salida[cols_x] = (salida[cols_x] - mu) / sigma
        ruta_out = carpeta / f"{nombre}.csv"
        salida.to_csv(ruta_out, index=False)
        filas_manifest.append({
            "archivo": str(ruta_out.relative_to(out)),
            "dataset": "NASA C-MAPSS FD001",
            "tarea": "regresion de RUL (UD9)",
            "split": nombre,
            "clase": "",
            "categoria": "",
            "fuente_url": FUENTES["cmapss"]["url"],
            "licencia": FUENTES["cmapss"]["licencia"],
            "bytes": ruta_out.stat().st_size,
            "sha256": sha256(ruta_out),
        })

    (carpeta / "scaler_cmapss.json").write_text(json.dumps({
        "columnas_x": cols_x,
        "media": mu.to_dict(),
        "desviacion": sigma.to_dict(),
        "ajustado_con": "solo particion train",
    }, indent=2), encoding="utf-8")

    rangos = []
    for nombre, parte in {"train": tr, "val": va, "test": te}.items():
        for u, g in parte.groupby("unidad"):
            rangos.append({
                "motor": u, "split": nombre,
                "ciclo_min": int(g["ciclo"].min()), "ciclo_max": int(g["ciclo"].max()),
                "filas": len(g),
            })
    pd.DataFrame(rangos).to_csv(carpeta / "split_por_motor.csv", index=False)

    auditoria = [
        "C-MAPSS: particion cronologica estricta por motor (70/15/15 de ciclos, en orden)",
        f"C-MAPSS: motores en train/val/test = {len(tr_u)}/{len(va_u)}/{len(te_u)}",
        f"C-MAPSS: filas train/val/test = {len(tr)}/{len(va)}/{len(te)}",
        f"C-MAPSS: sensores usados = {len(cols_x)} de {len(COLUMNAS_SENSORES)}",
    ]
    return filas_manifest, auditoria


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw", type=Path)
    ap.add_argument("--out", default="data", type=Path)
    ap.add_argument("--max-por-clase", default=MAX_IMG_POR_CLASE, type=int)
    ap.add_argument("--solo", choices=["ambos", "mvtec", "cmapss"], default="ambos")
    args = ap.parse_args()

    np.random.seed(SEED)
    args.out.mkdir(parents=True, exist_ok=True)

    manifest, auditoria = [], []
    if args.solo in ("ambos", "mvtec"):
        m, a = preparar_mvtec(args.raw, args.out, args.max_por_clase)
        manifest += m
        auditoria += a
    if args.solo in ("ambos", "cmapss"):
        m, a = preparar_cmapss(args.raw, args.out)
        manifest += m
        auditoria += a

    # Columnas exigidas por la plantilla oficial RNAP (auditoria de entrega).
    for fila in manifest:
        fila["ruta"] = f"{args.out.name}/{fila['archivo']}"
        fila["modalidad"] = "imagen" if fila["dataset"] == "MVTec AD" else "serie_temporal"
        fila["tamano_kb"] = round(fila["bytes"] / 1024, 1)
        fila["fuente_open_data"] = fila["dataset"]
        fila["ground_truth"] = fila["clase"] if fila["clase"] else "RUL"

    pd.DataFrame(manifest).to_csv(args.out / "manifest.csv", index=False)

    for nombre_fuente, datos in FUENTES.items():
        if not datos["url"]:
            auditoria.append(f"AVISO: falta la URL oficial de {nombre_fuente} en FUENTES; completarla antes de entregar")

    mb = tamano_total_bytes(args.out) / 1e6
    auditoria.append(f"Tamano total de data/: {mb:.1f} MB (limite {LIMITE_MB} MB)")
    auditoria.append(f"SEED = {SEED}")
    auditoria.append("Estado: " + ("OK" if mb <= LIMITE_MB else "EXCEDE EL LIMITE, reduzca --max-por-clase"))
    (args.out / "audit_split.txt").write_text("\n".join(auditoria) + "\n", encoding="utf-8")

    print("\n".join(auditoria))
    if mb > LIMITE_MB:
        raise SystemExit("Se excedio el limite de 300 MB.")


if __name__ == "__main__":
    main()
