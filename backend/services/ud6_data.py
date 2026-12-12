from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

SEED = 42
IMG_SIZE = 128
DATASET_NOMBRE = "MVTec AD"


def raiz_repo() -> Path:
    return Path(__file__).resolve().parents[2]


def cargar_manifest(root: Path, dataset: str = DATASET_NOMBRE) -> pd.DataFrame:
    df = pd.read_csv(Path(root) / "data" / "manifest.csv")
    df = df[df["dataset"] == dataset].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"manifest.csv no tiene filas de '{dataset}'.")
    return df


def definir_clases(df: pd.DataFrame, modo: str):
    if modo == "binario":
        return ["good", "defecto"]
    return sorted(df["clase"].unique())


def etiquetar(df: pd.DataFrame, clases, modo: str) -> np.ndarray:
    if modo == "binario":
        return (df["clase"] != "good").astype(int).to_numpy()
    idx = {c: i for i, c in enumerate(clases)}
    return df["clase"].map(idx).to_numpy()


def leer_imagen(ruta, size: int = IMG_SIZE) -> torch.Tensor:
    img = Image.open(ruta).convert("RGB").resize((size, size), Image.BILINEAR)
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)


class MVTecDataset(Dataset):
    def __init__(self, X_uint8, y, mean, std, augment=False):
        self.X, self.y = X_uint8, torch.as_tensor(y, dtype=torch.long)
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].float() / 255.0
        if self.augment:
            pad = 8
            x = F.pad(x.unsqueeze(0), (pad,) * 4, mode="reflect").squeeze(0)
            dy, dx = np.random.randint(0, 2 * pad + 1, size=2)
            x = x[:, dy:dy + self.X.shape[2], dx:dx + self.X.shape[3]]
            x = (x * float(np.random.uniform(0.9, 1.1))).clamp(0, 1)  # brillo leve
            x = (x + 0.01 * torch.randn_like(x)).clamp(0, 1)           # ruido leve
        return (x - self.mean) / self.std, self.y[i]


def _cargar_split(df, root, nombre, clases, modo, size):
    d = df[df["split"] == nombre].reset_index(drop=True)
    X = torch.stack([leer_imagen(Path(root) / "data" / a, size) for a in d["archivo"]])
    return X, etiquetar(d, clases, modo)


def construir_datos(root=None, modo="multiclase", batch=16, size=IMG_SIZE, num_workers=0):
    root = Path(root) if root else raiz_repo()
    df = cargar_manifest(root)
    clases = definir_clases(df, modo)

    Xtr, ytr = _cargar_split(df, root, "train", clases, modo, size)
    Xva, yva = _cargar_split(df, root, "val", clases, modo, size)
    Xte, yte = _cargar_split(df, root, "test", clases, modo, size)

    mean = (Xtr.float() / 255.0).mean(dim=(0, 2, 3)).tolist()
    std = (Xtr.float() / 255.0).std(dim=(0, 2, 3)).tolist()

    g = torch.Generator().manual_seed(SEED)
    ds_tr = MVTecDataset(Xtr, ytr, mean, std, augment=True)
    ds_va = MVTecDataset(Xva, yva, mean, std)
    ds_te = MVTecDataset(Xte, yte, mean, std)
    return {
        "train": DataLoader(ds_tr, batch_size=batch, shuffle=True, drop_last=True,
                            generator=g, num_workers=num_workers),
        "val": DataLoader(ds_va, batch_size=batch, num_workers=num_workers),
        "test": DataLoader(ds_te, batch_size=batch, num_workers=num_workers),
        "clases": clases, "mean": mean, "std": std, "y_train": ytr,
        "size": size, "modo": modo,
        "n": {"train": len(ytr), "val": len(yva), "test": len(yte)},
    }