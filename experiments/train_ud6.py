import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.services.ud6_cnn import CNNPropia, cam_a_tamano, contar_parametros, gradcam
from backend.services.ud6_data import SEED, construir_datos


def fijar_semilla(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def macro_f1(y, p):
    return f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0)


@torch.no_grad()
def evaluar(model, loader, device, criterio=None):
    model.eval()
    ys, ps, perdida, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if criterio is not None:
            perdida += criterio(logits, y).item() * len(y)
        n += len(y)
        ys.append(y.cpu().numpy())
        ps.append(logits.argmax(1).cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {"loss": perdida / max(n, 1), "acc": accuracy_score(y, p), "macro_f1": macro_f1(y, p), "y": y, "p": p}


def graficar_curvas(hist, ruta):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    ax[0].plot(hist["epoca"], hist["loss_train"], label="train")
    ax[0].plot(hist["epoca"], hist["loss_val"], label="val")
    ax[0].set(title="Loss (UD6 CNN propia)", xlabel="Epoca", ylabel="CrossEntropy")
    ax[1].plot(hist["epoca"], hist["f1_train"], label="train")
    ax[1].plot(hist["epoca"], hist["f1_val"], label="val")
    ax[1].set(title="Macro-F1", xlabel="Epoca", ylabel="Macro-F1", ylim=(0, 1.02))
    for a in ax:
        a.grid(ls="--", alpha=0.5)
        a.legend()
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def graficar_confusion(y, p, clases, ruta):
    cm = confusion_matrix(y, p, labels=range(len(clases)))
    fig, ax = plt.subplots(figsize=(max(5, 0.6 * len(clases) + 2),) * 2, dpi=150)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(clases)), clases, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(clases)), clases, fontsize=7)
    for i in range(len(clases)):
        for j in range(len(clases)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xlabel="Prediccion", ylabel="Real", title="Matriz de confusion (test)")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def graficar_gradcam(model, loader, datos, device, ruta, max_por_grupo=4):
    clases = datos["clases"]
    mean = torch.tensor(datos["mean"]).view(3, 1, 1)
    std = torch.tensor(datos["std"]).view(3, 1, 1)
    aciertos, errores = [], []
    for x, y in loader.dataset:
        xb = x.unsqueeze(0).to(device)
        cam, pred, probs = gradcam(model, xb)
        item = (x, int(y), pred, float(probs[pred]), cam)
        (aciertos if pred == int(y) else errores).append(item)
    muestras = [("OK", m) for m in aciertos[:max_por_grupo]] + [("ERROR", m) for m in errores[:max_por_grupo]]
    if not muestras:
        return
    cols = min(4, len(muestras))
    filas = int(np.ceil(len(muestras) / cols))
    fig, axes = plt.subplots(filas, cols, figsize=(3.2 * cols, 3.4 * filas), dpi=150, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (tag, (x, real, pred, prob, cam)) in zip(axes.ravel(), muestras):
        img = (x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.imshow(cam_a_tamano(cam, img.shape[0]), cmap="jet", alpha=0.45)
        ax.set_title(f"{tag}\nreal={clases[real]}\npred={clases[pred]} ({prob:.2f})", fontsize=7,
                     color="green" if tag == "OK" else "red")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["multiclase", "binario"], default="multiclase")
    ap.add_argument("--epocas", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args()

    fijar_semilla()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device} | modo: {a.modo} | SEED={SEED}")

    datos = construir_datos(a.root, a.modo, a.batch, a.size)
    clases = datos["clases"]
    print(f"Clases ({len(clases)}): {clases}")
    print(f"Imagenes train/val/test: {datos['n']}")

    conteo = np.bincount(datos["y_train"], minlength=len(clases)).astype(np.float32)
    pesos = conteo.sum() / (len(clases) * np.maximum(conteo, 1))
    criterio = nn.CrossEntropyLoss(weight=torch.tensor(pesos, device=device), label_smoothing=0.05)

    model = CNNPropia(num_classes=len(clases)).to(device)
    total, entren, pct = contar_parametros(model)
    print(f"Parametros: {total:,} (entrenables {entren:,} = {pct:.1f}%)")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epocas)

    hist = {k: [] for k in ["epoca", "loss_train", "f1_train", "loss_val", "f1_val", "acc_val"]}
    mejor_f1, mejor_estado, mejor_ep = -1.0, None, 0
    t0 = time.perf_counter()
    for ep in range(1, a.epocas + 1):
        model.train()
        ys, ps, perdida, n = [], [], 0.0, 0
        for x, y in datos["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = criterio(logits, y)
            loss.backward()
            opt.step()
            perdida += loss.item() * len(y)
            n += len(y)
            ys.append(y.cpu().numpy())
            ps.append(logits.argmax(1).cpu().numpy())
        sched.step()
        f1_tr = macro_f1(np.concatenate(ys), np.concatenate(ps))
        val = evaluar(model, datos["val"], device, criterio)
        for k, v in zip(hist, [ep, perdida / n, f1_tr, val["loss"], val["macro_f1"], val["acc"]]):
            hist[k].append(v)
        if val["macro_f1"] > mejor_f1:
            mejor_f1, mejor_ep, mejor_estado = val["macro_f1"], ep, copy.deepcopy(model.state_dict())
        if ep == 1 or ep % 5 == 0 or ep == a.epocas:
            print(f"ep {ep:3d} | loss tr {perdida / n:.3f} val {val['loss']:.3f} | "
                  f"F1 tr {f1_tr:.3f} val {val['macro_f1']:.3f}")
    t_total = time.perf_counter() - t0
    t_epoca = t_total / a.epocas

    model.load_state_dict(mejor_estado)
    val = evaluar(model, datos["val"], device, criterio)
    test = evaluar(model, datos["test"], device, criterio)
    print(f"\nMejor epoca (val): {mejor_ep} | VAL F1={val['macro_f1']:.3f} acc={val['acc']:.3f}"
          f" | TEST F1={test['macro_f1']:.3f} acc={test['acc']:.3f}")

    # ---- guardado
    (a.root / "models" / "checkpoints").mkdir(parents=True, exist_ok=True)
    (a.root / "experiments" / "figures").mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "clases": clases, "modo": a.modo, "size": a.size,
        "mean": datos["mean"], "std": datos["std"], "seed": SEED, "mejor_epoca": mejor_ep,
    }, a.root / "models" / "checkpoints" / "ud6_cnn.pt")

    pd.DataFrame(hist).to_csv(a.root / "experiments" / "ud6_historial.csv", index=False)
    graficar_curvas(hist, a.root / "experiments" / "figures" / "ud6_curvas.png")
    graficar_confusion(test["y"], test["p"], clases, a.root / "experiments" / "figures" / "ud6_matriz_confusion.png")
    graficar_gradcam(model, datos["test"], datos, device, a.root / "experiments" / "figures" / "ud6_gradcam.png")

    resultados = {
        "modo": a.modo, "clases": clases, "n_imagenes": datos["n"], "seed": SEED,
        "epocas": a.epocas, "mejor_epoca": mejor_ep, "lr": a.lr, "batch": a.batch,
        "params_total": total, "params_entrenables": entren, "pct_entrenables": round(pct, 2),
        "tiempo_total_s": round(t_total, 1), "tiempo_por_epoca_s": round(t_epoca, 3),
        "val": {"macro_f1": round(val["macro_f1"], 4), "acc": round(val["acc"], 4)},
        "test": {"macro_f1": round(test["macro_f1"], 4), "acc": round(test["acc"], 4)},
    }
    (a.root / "experiments" / "ud6_resultados.json").write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame([{
        "Unidad": "UD6_Vision", "Modelo": "CNN_Propia", "Params_Entrenables": entren,
        "Pct_Params_Entrenables": round(pct, 2), "Tiempo_Entreno_s": round(t_total, 1),
        "Tiempo_Epoca_s": round(t_epoca, 3), "Metrica_Test_Nombre": f"Macro_F1_{a.modo}",
        "Metrica_Test_Valor": round(test["macro_f1"], 4),
    }]).to_csv(a.root / "experiments" / "ud6_ablation_row.csv", index=False)
    print("Archivos guardados en models/checkpoints y experiments/.")


if __name__ == "__main__":
    main()