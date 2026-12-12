from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

CKPT_REL = Path("models") / "checkpoints" / "ud6_cnn.pt"

# Modelo
class BloqueRes(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.atajo = None
        if stride != 1 or cin != cout:
            self.atajo = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.atajo is None else self.atajo(x)))


class CNNPropia(nn.Module):
    def __init__(self, num_classes, in_ch=3, widths=(16, 32, 64, 128), dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, widths[0], 3, 2, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU()
        )
        capas, cin = [], widths[0]
        for i, w in enumerate(widths):
            capas.append(BloqueRes(cin, w, stride=1 if i == 0 else 2))
            capas.append(BloqueRes(w, w, stride=1))
            cin = w
        self.features = nn.Sequential(*capas)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(widths[-1], num_classes)

    def forward_features(self, x):
        return self.features(self.stem(x))

    def classify(self, feat):
        return self.fc(self.drop(self.pool(feat).flatten(1)))

    def forward(self, x):
        return self.classify(self.forward_features(x))


def contar_parametros(model):
    total = sum(p.numel() for p in model.parameters())
    entren = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, entren, 100.0 * entren / max(1, total)


# Grad-CAM
def gradcam(model, x, clase_idx=None):
    model.eval()
    with torch.enable_grad():
        feat = model.forward_features(x)
        feat.retain_grad()
        logits = model.classify(feat)
        if clase_idx is None:
            clase_idx = int(logits.argmax(1).item())
        model.zero_grad()
        logits[0, clase_idx].backward()
        pesos = feat.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((pesos * feat).sum(dim=1))[0]
    cam = cam / (cam.max() + 1e-8)
    probs = F.softmax(logits.detach(), dim=1)[0].cpu().numpy()
    return cam.detach().cpu().numpy(), clase_idx, probs


def cam_a_tamano(cam, size):
    t = torch.from_numpy(cam)[None, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()


# servicio
_CACHE = {}


def cargar_modelo(ckpt_path=None, device="cpu"):
    from backend.services.ud6_data import raiz_repo

    ruta = Path(ckpt_path) if ckpt_path else raiz_repo() / CKPT_REL
    if str(ruta) in _CACHE:
        return _CACHE[str(ruta)]
    if not ruta.exists():
        return None
    ck = torch.load(ruta, map_location=device)
    modelo = CNNPropia(num_classes=len(ck["clases"]))
    modelo.load_state_dict(ck["state_dict"])
    modelo.to(device).eval()
    _CACHE[str(ruta)] = (modelo, ck)
    return _CACHE[str(ruta)]


def _a_tensor(entrada, size, mean, std):
    if isinstance(entrada, torch.Tensor):
        x = entrada.float()
        return x.unsqueeze(0) if x.dim() == 3 else x
    if isinstance(entrada, (str, Path)):
        entrada = Image.open(entrada)
    if isinstance(entrada, np.ndarray):
        entrada = Image.fromarray(entrada.astype(np.uint8))
    img = entrada.convert("RGB").resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return ((x - m) / s).unsqueeze(0)


def run_ud6_cnn(image_tensor=None, con_gradcam=True, ckpt_path=None):
    if image_tensor is None:
        return {"unidad": "UD6", "modelo": "CNN_Propia", "estado": "sin_imagen"}
    cargado = cargar_modelo(ckpt_path)
    if cargado is None:
        return {"unidad": "UD6", "modelo": "CNN_Propia", "estado": "sin_checkpoint"}
    modelo, ck = cargado
    x = _a_tensor(image_tensor, ck["size"], ck["mean"], ck["std"])
    cam, idx, probs = gradcam(modelo, x) if con_gradcam else (None, None, None)
    if not con_gradcam:
        with torch.no_grad():
            probs = F.softmax(modelo(x), dim=1)[0].numpy()
        idx = int(probs.argmax())
    out = {
        "unidad": "UD6", "modelo": "CNN_Propia", "estado": "OK", "modo": ck["modo"],
        "clase_pred": ck["clases"][idx], "prob": round(float(probs[idx]), 4),
        "probabilidades": {c: round(float(p), 4) for c, p in zip(ck["clases"], probs)},
        "gradcam_ready": bool(con_gradcam),
    }
    if con_gradcam:
        out["gradcam"] = np.round(cam, 3).tolist()  # mapa 8x8 en 0..1 (la UI lo escala)
    return out