# Capa 3 — Presentación (UD10) · Proyecto Final RNAP · Equipo 1
#
# Esta capa SOLO se comunica con RNAPBackendService (Capa 2). No carga
# checkpoints ni ejecuta modelos: recibe un DTO y lo convierte en vistas.
# Las figuras y la tabla de ablación se leen como artefactos ya generados
# por /experiments.
#
# Ejecutar desde la raíz del repositorio:  python -m frontend.app_gradio

import inspect
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from backend.pipeline import RNAPBackendService


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"

backend = RNAPBackendService()


# ---------------------------------------------------------------------------
# Vocabulario y paleta
# ---------------------------------------------------------------------------

CLASES_ES = {
    "good": "Sana",
    "bent": "Doblada",
    "broken_large": "Rotura grande",
    "broken_small": "Rotura pequeña",
    "color": "Mancha de color",
    "contamination": "Contaminación",
    "flip": "Invertida",
    "manipulated_front": "Frente manipulado",
    "scratch": "Rayón",
    "scratch_head": "Rayón en cabeza",
    "scratch_neck": "Rayón en cuello",
    "thread_side": "Rosca lateral dañada",
    "thread_top": "Rosca superior dañada",
}

MODELOS = {
    "cnn": "CNN propia",
    "transfer": "ViT Transfer",
    "lora": "ViT LoRA",
    "vae": "VAE",
    "rnn": "RNN",
    "lstm": "LSTM",
    "gru": "GRU",
}

# Paleta neón validada para superficie oscura #0d1020 (lightness band, CVD y
# contraste: todas las comprobaciones pasan con --pairs all). Estados reservados.
SERIES = {"rnn": "#10b0c8", "lstm": "#b02fd4", "gru": "#b58700"}
SUPERFICIE = "#0d1020"
TINTA = "#e6f0ff"
TINTA_2 = "#8b9bb8"
REJILLA = "#1c2540"

NIVELES = {
    "Bajo":     ("#0aac23", "#05060d", "✓", "Bajo"),
    "Moderado": ("#fbb315", "#05060d", "!", "Moderado"),
    "Alto":     ("#f18a59", "#05060d", "▲", "Alto"),
    "Critico":  ("#dc3c3d", "#ffffff", "✕", "Crítico"),
}


def clase_es(clase):
    return CLASES_ES.get(clase, clase)


def insignia(nivel, texto=None):
    fondo, tinta, icono, nombre = NIVELES[nivel]
    return (f"<span class='badge' style='background:{fondo};color:{tinta}'>"
            f"{icono} {texto or 'Riesgo ' + nombre}</span>")


def estilo_ejes(ax):
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(REJILLA)
    ax.tick_params(colors=TINTA_2, labelsize=9, length=0)
    ax.grid(color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)


def figura(ancho, alto):
    fig = Figure(figsize=(ancho, alto), dpi=120, facecolor=SUPERFICIE)
    ax = fig.subplots()
    ax.set_facecolor(SUPERFICIE)
    return fig, ax


# ---------------------------------------------------------------------------
# Vistas del diagnóstico (convierten el DTO en componentes)
# ---------------------------------------------------------------------------

def tile(etiqueta, valor, detalle=""):
    return (f"<div class='tile'><div class='tile-label'>{etiqueta}</div>"
            f"<div class='tile-value'>{valor}</div>"
            f"<div class='tile-sub'>{detalle}</div></div>")


def tarjeta_resultado(dto, modelo_visual, modelo_secuencial):
    fusion = dto["fusion_tardia"]
    resumen = dto["resumen_ejecucion"]
    visual = dto["ud7_lora"] if modelo_visual == "lora" else dto["ud7_transfer"]
    seq = dto["ud9_sequences"].get(modelo_secuencial)

    tiles = []
    if visual:
        prob_defecto = 1 - visual["probabilidades"]["good"]
        tiles.append(tile("Probabilidad de defecto", f"{prob_defecto:.0%}",
                          f"{MODELOS[modelo_visual]} · {clase_es(visual['clase'])}"))
    if seq:
        tiles.append(tile("Vida útil remanente", f"{seq['rul']:.0f} <small>ciclos</small>",
                          f"{MODELOS[modelo_secuencial]} · motor {seq['motor']}"))
    tiles.append(tile("Modelos ejecutados",
                      f"{resumen['modelos_exitosos']}/{resumen['modelos_solicitados']}",
                      "sin errores" if not dto["errores"] else "diagnóstico parcial"))

    errores = ""
    if dto["errores"]:
        items = "".join(f"<li><b>{MODELOS.get(n, n)}</b>: {e['mensaje']}</li>"
                        for n, e in dto["errores"].items())
        errores = f"<div class='alerta'>Algunos modelos no respondieron:<ul>{items}</ul></div>"

    if fusion["estado"] == "OK":
        cabecera = f"""
  <div class='hero-top'>
    <div>
      <div class='eyebrow'>Diagnóstico integrado</div>
      {insignia(fusion['nivel_riesgo'])}
    </div>
    <div class='score'>{fusion['score_combinado'] * 100:.0f}<span>/100</span></div>
  </div>
  <p class='hero-msg'>{fusion['recomendacion']}</p>"""
        formula = f"""
  <details class='detalle'>
    <summary>¿Cómo se calcula el índice?</summary>
    <p>Fusión tardía: <b>{fusion['peso_visual']}</b> × probabilidad de defecto
    ({fusion['riesgo_visual']:.0%}) + <b>{fusion['peso_secuencial']}</b> × (1 − RUL/125)
    ({fusion['riesgo_secuencial']:.0%}). Niveles: Moderado ≥ 25, Alto ≥ 50, Crítico ≥ 75.
    Pesos y umbrales fijados de forma heurística, sin calibrar con fallas reales.</p>
  </details>"""
    else:
        falta = "un CSV de sensores" if visual or dto["ud6_cnn"] else "una imagen de la pieza"
        cabecera = f"""
  <div class='eyebrow'>Diagnóstico individual</div>
  <p class='hero-msg'>Agrega {falta} para obtener el índice de riesgo combinado.</p>"""
        formula = ""

    return (f"<div class='card hero'>{cabecera}"
            f"<div class='tiles'>{''.join(tiles)}</div>{errores}{formula}</div>")


def tabla_modelos(dto):
    filas, defectos, total = [], 0, 0
    for clave, nombre in [("ud6_cnn", "cnn"), ("ud7_transfer", "transfer"), ("ud7_lora", "lora")]:
        r = dto[clave]
        if not r:
            continue
        clase = r.get("clase_pred", r.get("clase"))
        conf = r.get("prob", r.get("confianza"))
        total += 1
        defectos += clase != "good"
        etiqueta = ("<span class='pill ok'>Sana</span>" if clase == "good"
                    else "<span class='pill bad'>Defecto</span>")
        filas.append(f"""
<tr><td class='m'>{MODELOS[nombre]}</td><td>{clase_es(clase)}</td>
<td><div class='conf'><span style='width:{conf * 100:.0f}%'></span></div></td>
<td class='num'>{conf:.0%}</td><td>{etiqueta}</td></tr>""")
    vae = dto["ud8_latent_vae"]
    if vae:
        etiqueta = ("<span class='pill bad'>Anomalía</span>" if vae["anomalia"]
                    else "<span class='pill ok'>Normal</span>")
        filas.append(f"""
<tr><td class='m'>VAE</td><td>{vae['error_reconstruccion'] / vae['umbral']:.2f}× umbral</td>
<td></td><td></td><td>{etiqueta}</td></tr>""")
    if not filas:
        return ""
    return f"""
<div class='card'>
  <div class='card-title'>{defectos} de {total} clasificadores detectan defecto</div>
  <table class='tabla'>
    <tr><th>Modelo</th><th>Predicción</th><th colspan='2'>Confianza</th><th></th></tr>
    {''.join(filas)}
  </table>
</div>"""


def superponer_gradcam(ruta_imagen, resultado_cnn, lado=360):
    if not ruta_imagen or not resultado_cnn or "gradcam" not in resultado_cnn:
        return None
    with Image.open(ruta_imagen) as archivo:
        original = np.asarray(archivo.convert("RGB").resize((lado, lado)), dtype=np.float32)
    mapa = np.clip(np.asarray(resultado_cnn["gradcam"], dtype=np.float32), 0, 1)
    mapa = Image.fromarray((mapa * 255).astype(np.uint8)).resize((lado, lado), Image.BILINEAR)
    intensidad = (np.asarray(mapa, dtype=np.float32) / 255.0)[..., None]
    # Una sola tinta (rojo) cuya opacidad crece con la activación.
    rojo = np.array([255, 43, 214], dtype=np.float32)
    mezcla = original * (1 - 0.6 * intensidad) + rojo * (0.6 * intensidad)
    return Image.fromarray(mezcla.clip(0, 255).astype(np.uint8))


def vistas_vae(ruta_imagen, vae, lado=300):
    if not vae:
        return None, None, ""
    recon = np.asarray(vae["reconstruccion"], dtype=np.uint8)
    tam = recon.shape[0]
    with Image.open(ruta_imagen) as archivo:
        original = np.asarray(archivo.convert("RGB").resize((tam, tam)), dtype=np.float32)
    error = np.abs(original - recon.astype(np.float32)).mean(axis=2) / 255.0
    rampa = LinearSegmentedColormap.from_list("cian", ["#05060d", "#0b4f63", "#10b0c8", "#c8f7ff"])
    color = rampa(error / max(float(error.max()), 1e-6))[..., :3]
    mapa = Image.fromarray((color * 255).astype(np.uint8)).resize((lado, lado), Image.NEAREST)
    recon_img = Image.fromarray(recon).resize((lado, lado), Image.NEAREST)

    err, umbral = vae["error_reconstruccion"], vae["umbral"]
    nivel = "Critico" if vae["anomalia"] else "Bajo"
    pos = min(err / (2 * umbral), 1) * 100
    color_barra = NIVELES[nivel][0]
    html = f"""
<div class='card'>
  <div class='hero-top'>
    {insignia(nivel, vae['diagnostico'])}
    <span class='muted'>Error {err:.4f} · umbral {umbral:.4f}</span>
  </div>
  <div class='gauge'><span style='width:{pos:.0f}%;background:{color_barra}'></span><i></i></div>
  <p class='muted small'>El VAE aprendió a reconstruir solo piezas sanas: un error mayor al umbral
  indica anomalía. AUROC en test 0.55, así que se usa como señal auxiliar.</p>
</div>"""
    return recon_img, mapa, html


def grafica_rul(secuencias, seleccionado):
    if not secuencias:
        return None
    fig, ax = figura(8.5, 3.6)
    estilo_ejes(ax)
    real_dibujado = False
    for nombre in ["rnn", "lstm", "gru"]:
        r = secuencias.get(nombre)
        if not r:
            continue
        if r["rul_real"] is not None and not real_dibujado:
            ax.plot(r["ciclos"], r["rul_real"], color=TINTA, linestyle="--",
                    linewidth=1.8, label="RUL real")
            real_dibujado = True
        activo = nombre == seleccionado
        ax.plot(r["ciclos"], r["predicciones"], color=SERIES[nombre],
                linewidth=3 if activo else 2, alpha=1 if activo else 0.9,
                label=nombre.upper())
    sel = secuencias.get(seleccionado)
    if sel:
        ax.scatter([sel["ciclos"][-1]], [sel["rul"]], s=55, color=SERIES[seleccionado],
                   edgecolor="white", linewidth=2, zorder=5)
        ax.annotate(f"{sel['rul']:.0f} ciclos", (sel["ciclos"][-1], sel["rul"]),
                    xytext=(8, 6), textcoords="offset points", color=TINTA, fontsize=9)
    ax.set_xlabel("Ciclo de operación", color=TINTA_2, fontsize=9)
    ax.set_ylabel("RUL (ciclos)", color=TINTA_2, fontsize=9)
    ax.set_ylim(0, max(ax.get_ylim()[1], 10) * 1.1)
    ax.legend(frameon=False, fontsize=9, loc="upper center", labelcolor=TINTA,
              bbox_to_anchor=(0.5, -0.2), ncol=4)
    fig.tight_layout()
    return fig


def resumen_rul(secuencias, seleccionado):
    if not secuencias:
        return ""
    celdas = []
    for nombre in ["rnn", "lstm", "gru"]:
        r = secuencias.get(nombre)
        if not r:
            continue
        real = r["rul_real"][-1] if r["rul_real"] is not None else None
        detalle = "" if real is None else f"real {real:.0f} · dif. {r['rul'] - real:+.0f}"
        activo = " activo" if nombre == seleccionado else ""
        celdas.append(f"<div class='tile{activo}'><div class='tile-label'>"
                      f"<i class='dot' style='background:{SERIES[nombre]}'></i>{nombre.upper()}"
                      f"{' · usado en la fusión' if activo else ''}</div>"
                      f"<div class='tile-value'>{r['rul']:.0f} <small>ciclos</small></div>"
                      f"<div class='tile-sub'>{detalle}</div></div>")
    return f"<div class='tiles'>{''.join(celdas)}</div>"


# ---------------------------------------------------------------------------
# Acción principal
# ---------------------------------------------------------------------------

def ejecutar_diagnostico(imagen, archivo_csv, motor, normalizado,
                         modelo_visual, modelo_secuencial):
    if imagen is None and archivo_csv is None:
        raise gr.Error("Carga una imagen de pieza, un CSV de sensores, o ambos.")
    try:
        dto = backend.predict_multimodal(
            image_tensor=imagen,
            seq_window=archivo_csv,
            # Campo vacio -> None: el backend usa el primer motor del CSV.
            motor=None if motor is None else int(motor),
            normalizado=normalizado,
            modelo_visual=modelo_visual,
            modelo_secuencial=modelo_secuencial,
        )
    except Exception as error:
        raise gr.Error(str(error))

    cnn = dto["ud6_cnn"]
    nota_cam = (f"<p class='muted small center'>Zonas que más influyeron en la CNN propia "
                f"(predicción: <b>{clase_es(cnn['clase_pred'])}</b>, {cnn['prob']:.0%}).</p>"
                if cnn else "")
    recon, mapa_error, html_vae = vistas_vae(imagen, dto["ud8_latent_vae"])
    secuencias = dto["ud9_sequences"]

    return (
        tarjeta_resultado(dto, modelo_visual, modelo_secuencial),
        superponer_gradcam(imagen, cnn),
        nota_cam,
        tabla_modelos(dto),
        recon,
        mapa_error,
        html_vae,
        grafica_rul(secuencias, modelo_secuencial),
        resumen_rul(secuencias, modelo_secuencial),
    )


EJEMPLOS = {
    "Pieza con rayón": ("data/mvtec/test/scratch/metal_nut_005.png", "data/cmapss/test.csv", 1),
    "Botella sana": ("data/mvtec/test/good/bottle_006.png", "data/cmapss/test.csv", 24),
    "Botella rota": ("data/mvtec/test/broken_large/bottle_002.png", "data/cmapss/test.csv", 50),
}


def cargar_ejemplo(nombre):
    img, csv, motor = EJEMPLOS[nombre]
    return str(ROOT / img), str(ROOT / csv), motor


# ---------------------------------------------------------------------------
# Evaluación (artefactos de /experiments)
# ---------------------------------------------------------------------------

def cargar_ablacion():
    ruta = EXP / "ablation_summary.csv"
    return pd.read_csv(ruta) if ruta.exists() else pd.DataFrame()


NOMBRES_ABL = {
    "ud6_cnn": "CNN propia",
    "ud7_transfer": "ViT full fine-tuning",
    "ud7_lora": "ViT + LoRA (r=8)",
    "ud8_vae": "ConvVAE",
    "ud9_rnn": "RNN", "ud9_lstm": "LSTM", "ud9_gru": "GRU",
}


def tablas_ablacion(df):
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    df = df.assign(Modelo=df["model"].map(NOMBRES_ABL))
    df["Parámetros entrenables"] = df["trainable_params"].map(lambda v: f"{v:,.0f}")
    df["% entrenable"] = df["trainable_pct"].map(lambda v: f"{v:.2f} %")
    df["s/época"] = df["seconds_per_epoch"].round(2)
    comunes = ["Parámetros entrenables", "% entrenable", "s/época"]
    vision = df[df["unidad"].isin(["UD6", "UD7"])].assign(
        **{"Macro-F1": df["macro_f1"].round(3), "Accuracy": df["accuracy"].round(3)}
    )[["Modelo", "Macro-F1", "Accuracy", *comunes]]
    vae = df[df["unidad"] == "UD8"].assign(
        AUROC=df["auroc"].round(3), Accuracy=df["accuracy"].round(3)
    )[["Modelo", "AUROC", "Accuracy", *comunes]]
    seq = df[df["unidad"] == "UD9"].assign(
        **{"RMSE": df["rmse"].round(2), "MAE": df["mae"].round(2)}
    )[["Modelo", "RMSE", "MAE", *comunes]]
    return vision, vae, seq


def grafica_barras(etiquetas, valores, titulo, formato):
    fig, ax = figura(8.4, 2.9)
    estilo_ejes(ax)
    ax.grid(axis="y", visible=False)
    pos = np.arange(len(etiquetas))
    ax.barh(pos, valores, color=SERIES["rnn"], height=0.5)
    ax.set_yticks(pos, etiquetas)
    ax.tick_params(axis="y", colors=TINTA, labelsize=9.5)
    ax.invert_yaxis()
    tope = max(valores) * 1.2
    ax.set_xlim(0, tope)
    for p, v in zip(pos, valores):
        ax.text(v + tope * 0.015, p, formato.format(v), va="center", color=TINTA, fontsize=9)
    ax.set_title(titulo, color=TINTA, fontsize=10, loc="left", pad=8)
    fig.tight_layout()
    return fig


def galeria(rutas):
    return [(str(EXP / r), t) for r, t in rutas if (EXP / r).exists()]


FIG_VISION = [
    ("figures/ud6_matriz_confusion.png", "UD6 · Matriz de confusión"),
    ("figures/ud6_gradcam.png", "UD6 · Grad-CAM"),
    ("figures/ud6_curvas.png", "UD6 · Curvas"),
    ("results/ud7_transfer/curves.png", "UD7 · Full fine-tuning"),
    ("results/ud7_lora/curves.png", "UD7 · LoRA"),
]
FIG_VAE = [
    ("results/ud8_vae/latent_tsne.png", "Espacio latente (t-SNE)"),
    ("results/ud8_vae/reconstructions.png", "Reconstrucciones"),
    ("results/ud8_vae/roc.png", "Curva ROC"),
    ("results/ud8_vae/curves.png", "Curvas de pérdida"),
]
FIG_SEQ = [
    ("results/ud9_rnn/rul.png", "RNN · predicho vs real"),
    ("results/ud9_lstm/rul.png", "LSTM · predicho vs real"),
    ("results/ud9_gru/rul.png", "GRU · predicho vs real"),
    ("results/ud9_rnn/curves.png", "RNN · curvas"),
    ("results/ud9_lstm/curves.png", "LSTM · curvas"),
    ("results/ud9_gru/curves.png", "GRU · curvas"),
]


def kpis(df):
    if df.empty:
        return ""
    fila = df.set_index("model")
    return "<div class='tiles kpis'>" + "".join([
        tile("Mejor Macro-F1 visual", f"{fila.loc['ud7_transfer', 'macro_f1']:.2f}", "ViT full fine-tuning"),
        tile("Parámetros entrenados con LoRA", f"{fila.loc['ud7_lora', 'trainable_pct']:.1f}%",
             f"{fila.loc['ud7_lora', 'trainable_params']:,.0f} de {fila.loc['ud7_lora', 'total_params']:,.0f}"),
        tile("AUROC de anomalías (VAE)", f"{fila.loc['ud8_vae', 'auroc']:.2f}", "0.5 equivale al azar"),
        tile("Menor RMSE de RUL", f"{fila.loc['ud9_rnn', 'rmse']:.1f} <small>ciclos</small>", "RNN"),
    ]) + "</div>"


# ---------------------------------------------------------------------------
# Contenido fijo
# ---------------------------------------------------------------------------

ENCABEZADO = """
<div class='header'>
  <div>
    <div class='kicker'>// RNAP · UD6–UD10 · EQUIPO 1</div>
    <div class='brand' data-text='INDUSTRIALPREDICT'>INDUSTRIAL<span>PREDICT</span><em>.AI</em></div>
    <div class='brand-sub'>Diagnóstico predictivo de defectos industriales y vida útil de motores</div>
  </div>
  <div class='header-meta'>
    <span class='sys'><i></i>SISTEMA EN LÍNEA</span>
    <span class='badge-soft'>PROTOTIPO ACADÉMICO</span>
  </div>
</div>"""

ETICA = """
<div class='nota-etica'><b>Uso exclusivamente académico.</b> El sistema recomienda, no decide:
toda alerta debe ser revisada por una persona calificada antes de actuar sobre una pieza o un motor.</div>
<div class='grid-2'>
  <div class='card'>
    <div class='card-title'>Datos y representatividad</div>
    <ul>
      <li>MVTec AD: solo 3 tipos de pieza, fotografiadas con luz y fondo de laboratorio.
          En planta el desempeño puede caer.</li>
      <li>250 imágenes de entrenamiento para 13 clases; el VAE vio solo 58 piezas sanas.</li>
      <li>C-MAPSS son datos <b>simulados</b> por NASA, con una sola condición de operación.</li>
      <li>MVTec AD es CC BY-NC-SA 4.0: <b>no se permite uso comercial</b>.
          No se procesan datos personales.</li>
    </ul>
  </div>
  <div class='card'>
    <div class='card-title'>Errores con mayor costo</div>
    <ul>
      <li><b>Falso negativo:</b> <code>metal_nut_005</code> tiene un rayón y ViT Transfer
          la clasificó como sana (74 %). El VAE tampoco la detectó.</li>
      <li><b>Falso positivo:</b> <code>screw_000</code> está sana y generó una alerta
          <i>Crítica</i> al usar LoRA, lo que provocaría una parada innecesaria.</li>
      <li><b>RUL optimista:</b> al final de la vida del motor 1 el RUL real es 0 y los
          modelos predicen ~40 ciclos.</li>
    </ul>
  </div>
  <div class='card'>
    <div class='card-title'>Limitaciones del modelo</div>
    <ul>
      <li>Mejor Macro-F1 visual: 0.66. Ningún clasificador es confiable por sí solo.</li>
      <li>VAE con AUROC 0.55, cercano al azar: solo es una señal auxiliar.</li>
      <li>Los pesos de la fusión (0.55/0.45) y los umbrales son heurísticos, no calibrados.</li>
      <li>En algunos ejemplos, Grad-CAM muestra que la CNN se fija en el fondo y no en la pieza.</li>
    </ul>
  </div>
  <div class='card'>
    <div class='card-title'>Medidas incorporadas</div>
    <ul>
      <li><b>Transparencia:</b> Grad-CAM, confianza de cada modelo y la fórmula del índice.</li>
      <li><b>Tolerancia a fallos:</b> si un modelo falla se informa como diagnóstico parcial.</li>
      <li><b>Anti-leakage:</b> SEED = 42, splits sin duplicados y scaler ajustado solo con train.</li>
      <li><b>Antes de un uso real:</b> datos propios de planta, recalibrar umbrales y medir
          falsos negativos por tipo de defecto.</li>
    </ul>
  </div>
</div>"""

ARQUITECTURA = """
<div class='capas'>
  <div class='capa c3'><div class='capa-n'>Capa 3 · Presentación</div>
    <div>Esta interfaz Gradio (<code>frontend/</code>). Solo envía entradas al orquestador y
    muestra el resultado; no carga modelos.</div></div>
  <div class='flecha'>↕ DTO (diccionario JSON)</div>
  <div class='capa c2'><div class='capa-n'>Capa 2 · Lógica Deep Learning</div>
    <div class='chips'>
      <span>UD6 · CNN propia + Grad-CAM</span><span>UD7 · ViT Transfer + LoRA</span>
      <span>UD8 · ConvVAE</span><span>UD9 · RNN / LSTM / GRU</span>
      <span>RNAPBackendService + fusión tardía</span>
    </div></div>
  <div class='flecha'>↕ checkpoints y datos</div>
  <div class='capa c1'><div class='capa-n'>Capa 1 · Datos y persistencia</div>
    <div>MVTec AD y NASA C-MAPSS FD001 (<code>data/</code>), splits sin leakage,
    <code>manifest.csv</code> y checkpoints (<code>models/</code>).</div></div>
</div>
<div class='card'>
  <div class='card-title'>Entradas aceptadas</div>
  <ul>
    <li><b>Imagen:</b> PNG o JPG de una botella, tuerca o tornillo (ejemplos en <code>data/mvtec/test/</code>).</li>
    <li><b>CSV:</b> columnas <code>unidad</code>, <code>ciclo</code> y los 17 sensores; al menos 15 ciclos
    consecutivos por motor (ejemplo: <code>data/cmapss/test.csv</code>, motores 1–100).</li>
  </ul>
</div>"""


# ---------------------------------------------------------------------------
# Estilos
# ---------------------------------------------------------------------------

CSS = r"""@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&display=swap');

:root { --cy: #00f0ff; --mg: #ff2bd6; --am: #ffd000; --ink: #e6f0ff; --mute: #8b9bb8;
  --panel: rgba(13, 16, 32, 0.86); --line: rgba(0, 240, 255, 0.16); }

/* Ancho completo: sin márgenes laterales en monitores grandes */
.gradio-container { max-width: 100% !important; width: 100% !important; margin: 0 !important;
  padding: 0 clamp(12px, 2.5vw, 40px) 32px !important; }
footer { display: none !important; }

/* Fondo: rejilla tenue + halos de neón */
body, .gradio-container { background:
  radial-gradient(1200px 600px at 85% -10%, rgba(192, 38, 255, 0.16), transparent 60%),
  radial-gradient(900px 500px at -10% 10%, rgba(0, 217, 255, 0.12), transparent 60%),
  linear-gradient(rgba(0, 240, 255, 0.035) 1px, transparent 1px) 0 0 / 100% 32px,
  linear-gradient(90deg, rgba(0, 240, 255, 0.035) 1px, transparent 1px) 0 0 / 32px 100%,
  #05060d !important; background-attachment: fixed !important; }

/* Encabezado */
.header { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap;
  padding: 22px 2px 16px; margin-bottom: 6px; border-bottom: 1px solid var(--line);
  box-shadow: 0 1px 0 rgba(255, 43, 214, 0.25); }
.kicker { font-family: var(--font-mono); font-size: 11px; letter-spacing: 0.2em; color: var(--mg); margin-bottom: 6px; }
.brand { font-family: 'Orbitron', var(--font); font-weight: 800; font-size: clamp(22px, 3vw, 34px);
  letter-spacing: 0.06em; color: var(--ink); line-height: 1.05;
  text-shadow: 0 0 18px rgba(0, 240, 255, 0.35); }
.brand span { color: var(--cy); text-shadow: 0 0 12px rgba(0, 240, 255, 0.8); }
.brand em { font-style: normal; color: var(--mg); text-shadow: 0 0 12px rgba(255, 43, 214, 0.8); }
.brand-sub { font-size: 13.5px; color: var(--mute); margin-top: 6px; }
.header-meta { display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
  font-family: var(--font-mono); font-size: 11px; letter-spacing: 0.12em; }
.sys { color: #0aac23; display: inline-flex; align-items: center; gap: 8px; }
.sys i { width: 8px; height: 8px; border-radius: 50%; background: #0aac23; box-shadow: 0 0 10px #0aac23;
  animation: pulso 1.8s ease-in-out infinite; }
@keyframes pulso { 50% { opacity: 0.35; } }
.badge-soft { padding: 5px 10px; border: 1px solid rgba(255, 208, 0, 0.6); color: var(--am);
  background: rgba(255, 208, 0, 0.08); }

/* Pestañas */
.tab-nav button, button[role="tab"] { font-family: var(--font-mono) !important; letter-spacing: 0.06em;
  text-transform: uppercase; font-size: 12.5px !important; color: var(--mute) !important; }
.tab-nav button.selected, button[role="tab"][aria-selected="true"] { color: var(--cy) !important;
  border-color: var(--line) !important; text-shadow: 0 0 10px rgba(0, 240, 255, 0.6);
  box-shadow: inset 0 -2px 0 var(--cy) !important; }

/* Tarjetas con esquinas cortadas */
.card { position: relative; background: var(--panel); border: 1px solid var(--line); padding: 18px 20px;
  color: var(--ink); backdrop-filter: blur(6px);
  clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 14px 100%, 0 calc(100% - 14px)); }
.card::before { content: ""; position: absolute; top: 0; left: 0; width: 46px; height: 2px;
  background: var(--cy); box-shadow: 0 0 10px var(--cy); }
.card-title { font-family: var(--font-mono); font-size: 12.5px; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--cy); margin-bottom: 12px; }
.card ul { margin: 0; padding-left: 18px; font-size: 13.5px; line-height: 1.6; color: #c3d0ea; }
.card li { margin-bottom: 4px; }
.card li::marker { color: var(--mg); }
.card code { color: var(--cy); background: rgba(0, 240, 255, 0.08); padding: 1px 5px; }

.hero { padding: 22px 24px; border-color: rgba(0, 240, 255, 0.3);
  box-shadow: inset 0 0 40px rgba(0, 240, 255, 0.05); }
.hero-top { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
.eyebrow { font-family: var(--font-mono); font-size: 11px; letter-spacing: 0.2em; text-transform: uppercase;
  color: var(--mg); margin-bottom: 10px; }
.badge { display: inline-block; padding: 6px 14px; font-family: var(--font-mono); font-weight: 700;
  font-size: 13px; letter-spacing: 0.08em; text-transform: uppercase;
  clip-path: polygon(8px 0, 100% 0, calc(100% - 8px) 100%, 0 100%); }
.score { font-family: 'Orbitron', var(--font); font-size: clamp(38px, 5vw, 54px); font-weight: 800; line-height: 1;
  color: var(--ink); text-shadow: 0 0 16px rgba(0, 240, 255, 0.55), 0 0 2px #fff; }
.score span { font-size: 15px; font-weight: 600; color: var(--mute); margin-left: 4px; text-shadow: none; }
.hero-msg { font-size: 15.5px; font-weight: 600; margin: 14px 0 0; color: var(--ink); }

/* Indicadores */
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-top: 16px; }
.tile { border: 1px solid var(--line); padding: 12px 14px; background: rgba(5, 6, 13, 0.55);
  border-left: 2px solid var(--cy); }
.tile.activo { border-color: rgba(0, 240, 255, 0.55); border-left-color: var(--mg);
  box-shadow: 0 0 18px rgba(0, 240, 255, 0.12); }
.tile-label { font-family: var(--font-mono); font-size: 10.5px; letter-spacing: 0.12em; text-transform: uppercase;
  color: var(--mute); display: flex; align-items: center; gap: 6px; }
.tile-value { font-family: var(--font-mono); font-size: 24px; font-weight: 800; color: var(--ink); margin-top: 6px; }
.tile-value small { font-family: var(--font); font-size: 12px; font-weight: 500; color: var(--mute); }
.tile-sub { font-size: 12px; color: var(--mute); margin-top: 3px; }
.kpis { margin: 8px 0 16px; }
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; box-shadow: 0 0 8px currentColor; }

.detalle { margin-top: 14px; font-size: 13px; color: #c3d0ea; }
.detalle summary { cursor: pointer; color: var(--cy); font-family: var(--font-mono); font-size: 12px;
  letter-spacing: 0.06em; }
.detalle p { margin: 8px 0 0; line-height: 1.55; }
.alerta { margin-top: 14px; padding: 10px 14px; background: rgba(255, 208, 0, 0.07);
  border: 1px solid rgba(255, 208, 0, 0.45); font-size: 13px; color: #ffe27a; }
.alerta ul { margin: 6px 0 0 18px; }

/* Tabla de modelos */
.tabla { width: 100% !important; border-collapse: collapse !important; font-size: 13.5px; margin: 0 !important; }
.tabla, .tabla tr, .tabla th, .tabla td { border: none !important; background: transparent !important; }
.tabla th { text-align: left; font-family: var(--font-mono); font-size: 10.5px; letter-spacing: 0.12em;
  text-transform: uppercase; font-weight: 600; color: var(--mute);
  padding: 0 6px 8px; border-bottom: 1px solid var(--line) !important; }
.tabla td { padding: 9px 6px; border-bottom: 1px solid rgba(0, 240, 255, 0.07) !important; color: #c3d0ea;
  vertical-align: middle; }
.tabla tr:last-child td { border-bottom: none !important; }
.tabla td.m { font-weight: 700; color: var(--ink); white-space: nowrap; }
.tabla td.num { font-family: var(--font-mono); width: 44px; text-align: right; color: var(--ink); }
.conf { width: 64px; height: 4px; background: rgba(0, 240, 255, 0.12); overflow: hidden; }
.conf span { display: block; height: 100%; background: var(--cy); box-shadow: 0 0 8px var(--cy); }
.pill { padding: 3px 9px; font-family: var(--font-mono); font-size: 11px; font-weight: 700;
  letter-spacing: 0.06em; text-transform: uppercase; border: 1px solid; }
.pill.ok { color: #3ddc5a; border-color: rgba(10, 172, 35, 0.6); background: rgba(10, 172, 35, 0.1); }
.pill.bad { color: #ff6b6c; border-color: rgba(220, 60, 61, 0.7); background: rgba(220, 60, 61, 0.12); }

/* Medidor del VAE */
.gauge { position: relative; height: 6px; background: rgba(0, 240, 255, 0.1); margin: 16px 0 8px; }
.gauge span { position: absolute; left: 0; top: 0; bottom: 0; box-shadow: 0 0 10px currentColor; }
.gauge i { position: absolute; left: 50%; top: -5px; bottom: -5px; width: 2px; background: var(--ink); }

.muted { color: var(--mute); font-size: 13px; }
.small { font-size: 12.5px; line-height: 1.55; margin: 6px 0 0; }
.center { text-align: center; }

/* Ética y arquitectura */
.nota-etica { padding: 12px 16px; border: 1px solid rgba(255, 43, 214, 0.45); background: rgba(255, 43, 214, 0.07);
  color: #ffc2f2; font-size: 13.5px; margin-bottom: 14px; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); gap: 14px; }
.capas { display: flex; flex-direction: column; gap: 6px; margin-bottom: 14px; }
.capa { padding: 14px 18px; font-size: 13.5px; color: #c3d0ea; border: 1px solid; background: var(--panel); }
.capa-n { font-family: var(--font-mono); font-size: 12.5px; letter-spacing: 0.12em; text-transform: uppercase;
  font-weight: 700; margin-bottom: 8px; }
.c3 { border-color: rgba(0, 240, 255, 0.45); } .c3 .capa-n { color: var(--cy); }
.c2 { border-color: rgba(255, 43, 214, 0.45); } .c2 .capa-n { color: var(--mg); }
.c1 { border-color: rgba(255, 208, 0, 0.45); } .c1 .capa-n { color: var(--am); }
.capa code { color: var(--cy); }
.flecha { text-align: center; font-family: var(--font-mono); font-size: 11px; color: var(--mute); letter-spacing: 0.1em; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chips span { border: 1px solid rgba(255, 43, 214, 0.4); padding: 3px 10px; font-size: 12.5px; color: #f5c9ef; }

/* Controles */
#panel-entrada { gap: 12px; }
#btn-run { height: 48px; font-family: var(--font-mono); font-size: 14px; font-weight: 700;
  letter-spacing: 0.14em; text-transform: uppercase; box-shadow: 0 0 22px rgba(0, 217, 255, 0.35); }
#btn-run:hover { box-shadow: 0 0 30px rgba(192, 38, 255, 0.5); }
.ejemplos button { font-family: var(--font-mono); font-size: 11.5px !important; letter-spacing: 0.04em; }
.tabla-eval, .tabla-eval * { font-family: var(--font) !important; font-size: 13px; }
.gradio-container label span, .block-label { font-family: var(--font-mono); letter-spacing: 0.06em; }

/* Responsive */
@media (max-width: 1100px) {
  .tiles { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
}
@media (max-width: 760px) {
  .header { align-items: flex-start; }
  .header-meta { width: 100%; justify-content: space-between; }
  .card, .hero { padding: 14px 14px; }
  .tabla th:nth-child(3), .tabla td:nth-child(3) { display: none; }
  .tabla td, .tabla th { padding-left: 4px; padding-right: 4px; }
  .pill { padding: 2px 6px; font-size: 10px; }
  .tile-value { font-size: 20px; }
}
"""

# Fuerza el modo oscuro para que la app se vea igual en cualquier equipo.
FORZAR_OSCURO = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'dark') {
    url.searchParams.set('__theme', 'dark');
    window.location.replace(url.href);
  }
}
"""


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------

ablacion = cargar_ablacion()
t_vision, t_vae, t_seq = tablas_ablacion(ablacion)

VARIABLES_TEMA = {
    "body_background_fill": "#05060d",
    "body_text_color": "#dbe7ff",
    "body_text_color_subdued": "#8b9bb8",
    "background_fill_primary": "#0d1020",
    "background_fill_secondary": "#090c18",
    "block_background_fill": "rgba(13, 16, 32, 0.86)",
    "block_border_color": "rgba(0, 240, 255, 0.16)",
    "block_border_width": "1px",
    "block_shadow": "none",
    "block_label_background_fill": "#0a0d1a",
    "block_label_border_color": "rgba(0, 240, 255, 0.25)",
    "block_label_text_color": "#5ff3ff",
    "block_title_text_color": "#5ff3ff",
    "border_color_primary": "rgba(0, 240, 255, 0.16)",
    "border_color_accent": "#00f0ff",
    "color_accent": "#00f0ff",
    "color_accent_soft": "rgba(0, 240, 255, 0.12)",
    "input_background_fill": "#080b16",
    "input_border_color": "rgba(0, 240, 255, 0.2)",
    "input_border_color_focus": "#00f0ff",
    "button_primary_background_fill": "linear-gradient(90deg, #00d9ff 0%, #c026ff 100%)",
    "button_primary_background_fill_hover": "linear-gradient(90deg, #5ff3ff 0%, #d65cff 100%)",
    "button_primary_text_color": "#05060d",
    "button_primary_border_color": "transparent",
    "button_secondary_background_fill": "#0a0d1a",
    "button_secondary_background_fill_hover": "#121a33",
    "button_secondary_border_color": "rgba(0, 240, 255, 0.3)",
    "button_secondary_text_color": "#5ff3ff",
    "table_even_background_fill": "#0d1020",
    "table_odd_background_fill": "#090c18",
    "table_border_color": "rgba(0, 240, 255, 0.12)",
    "panel_background_fill": "#0a0d1a",
    "panel_border_color": "rgba(0, 240, 255, 0.16)",
    "link_text_color": "#5ff3ff",
    "checkbox_background_color": "#080b16",
    "checkbox_border_color": "rgba(0, 240, 255, 0.35)",
    "checkbox_background_color_selected": "#00d9ff",
}

tema = gr.themes.Base(
    primary_hue="cyan",
    neutral_hue="slate",
    radius_size="sm",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
)
# Mismos valores en modo claro y oscuro; solo se aplican las variables que existen.
_validas = set(inspect.signature(tema.set).parameters)
tema = tema.set(**{k: v for k, v in VARIABLES_TEMA.items() if k in _validas},
                **{f"{k}_dark": v for k, v in VARIABLES_TEMA.items() if f"{k}_dark" in _validas})

with gr.Blocks(title="IndustrialPredict AI · Equipo 1", theme=tema, css=CSS,
               js=FORZAR_OSCURO) as demo:

    gr.HTML(ENCABEZADO)

    with gr.Tab("Diagnóstico"):
        with gr.Row(equal_height=False):

            with gr.Column(scale=4, min_width=300, elem_id="panel-entrada"):
                imagen = gr.Image(label="Imagen de la pieza", type="filepath", height=250,
                                  sources=["upload", "clipboard"])
                archivo_csv = gr.File(label="Sensores del motor (CSV)", file_types=[".csv"],
                                      type="filepath", height=90)
                motor = gr.Number(label="Motor", value=1, precision=0, minimum=1,
                                  info="Vacío = primer motor del CSV")
                with gr.Accordion("Configuración de modelos", open=False):
                    modelo_visual = gr.Radio(
                        choices=[("ViT Transfer", "transfer"), ("ViT LoRA", "lora")],
                        value="transfer", label="Modelo visual para la fusión")
                    modelo_secuencial = gr.Radio(
                        choices=[("RNN", "rnn"), ("LSTM", "lstm"), ("GRU", "gru")],
                        value="rnn", label="Modelo secuencial para la fusión")
                    normalizado = gr.Checkbox(
                        label="CSV ya normalizado (desmarcar si son lecturas crudas)", value=True)
                boton = gr.Button("Ejecutar diagnóstico", variant="primary", elem_id="btn-run")
                gr.Markdown("<span class='muted'>Probar con un ejemplo</span>")
                with gr.Row(elem_classes="ejemplos"):
                    botones_ejemplo = [gr.Button(n, size="sm", variant="secondary", min_width=0) for n in EJEMPLOS]

            with gr.Column(scale=7, min_width=340):
                resultado = gr.HTML(
                    "<div class='card hero'><div class='eyebrow'>Resultado</div>"
                    "<p class='hero-msg'>Sube una imagen y/o un CSV de sensores, o prueba un ejemplo.</p>"
                    "<p class='muted small'>Con ambas entradas se calcula el índice de riesgo "
                    "combinado (fusión tardía).</p></div>")

                with gr.Tabs():
                    with gr.Tab("Inspección visual"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=5, min_width=260):
                                gradcam = gr.Image(label="Grad-CAM", interactive=False,
                                                   height=300, show_download_button=False)
                                nota_cam = gr.HTML()
                            with gr.Column(scale=7, min_width=300):
                                tabla = gr.HTML()
                    with gr.Tab("Anomalías (VAE)"):
                        vae_html = gr.HTML()
                        with gr.Row():
                            vae_recon = gr.Image(label="Reconstrucción", interactive=False,
                                                 height=260, show_download_button=False)
                            vae_error = gr.Image(label="Mapa de error", interactive=False,
                                                 height=260, show_download_button=False)
                    with gr.Tab("Vida útil (RUL)"):
                        rul_resumen = gr.HTML()
                        rul_plot = gr.Plot(show_label=False)

    with gr.Tab("Evaluación de modelos"):
        gr.HTML(kpis(ablacion))
        with gr.Tabs():
            with gr.Tab("Visión · UD6–UD7"):
                if not t_vision.empty:
                    with gr.Row():
                        gr.Plot(grafica_barras(list(t_vision["Modelo"]), list(t_vision["Macro-F1"]),
                                               "Macro-F1 en test (mayor es mejor)", "{:.3f}"),
                                show_label=False)
                        gr.Plot(grafica_barras(list(t_vision["Modelo"]), list(t_vision["s/época"]),
                                               "Segundos por época (menor es mejor)", "{:.1f} s"),
                                show_label=False)
                    gr.Dataframe(t_vision, interactive=False, elem_classes="tabla-eval")
                gr.Gallery(galeria(FIG_VISION), columns=5, height=280, object_fit="contain",
                           label="Figuras de entrenamiento", allow_preview=True)
            with gr.Tab("Espacio latente · UD8"):
                if not t_vae.empty:
                    gr.Dataframe(t_vae, interactive=False, elem_classes="tabla-eval")
                gr.Gallery(galeria(FIG_VAE), columns=4, height=300, object_fit="contain",
                           label="Figuras del VAE", allow_preview=True)
            with gr.Tab("Secuencias · UD9"):
                if not t_seq.empty:
                    with gr.Row():
                        gr.Plot(grafica_barras(list(t_seq["Modelo"]), list(t_seq["RMSE"]),
                                               "RMSE en test cronológico, ciclos (menor es mejor)",
                                               "{:.1f}"),
                                show_label=False)
                        gr.Dataframe(t_seq, interactive=False, elem_classes="tabla-eval")
                gr.Gallery(galeria(FIG_SEQ), columns=6, height=260, object_fit="contain",
                           label="Figuras de UD9", allow_preview=True)

    with gr.Tab("Auditoría ética"):
        gr.HTML(ETICA)

    with gr.Tab("Arquitectura"):
        gr.HTML(ARQUITECTURA)

    salidas = [resultado, gradcam, nota_cam, tabla, vae_recon, vae_error, vae_html,
               rul_plot, rul_resumen]
    entradas = [imagen, archivo_csv, motor, normalizado, modelo_visual, modelo_secuencial]

    boton.click(fn=ejecutar_diagnostico, inputs=entradas, outputs=salidas)
    for b in botones_ejemplo:
        b.click(fn=cargar_ejemplo, inputs=b, outputs=[imagen, archivo_csv, motor]).then(
            fn=ejecutar_diagnostico, inputs=entradas, outputs=salidas)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=True)
