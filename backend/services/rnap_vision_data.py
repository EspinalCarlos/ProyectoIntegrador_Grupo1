import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


def image_manifest(root):
    frame = pd.read_csv(root / "data" / "manifest.csv")
    return frame.loc[frame["dataset"] == "MVTec AD"]


class ManifestImages(Dataset):
    def __init__(self, root, frame, transform, labels):
        if frame.empty:
            raise ValueError("The requested image partition is empty.")
        self.paths = [root / "data" / name for name in frame["archivo"]]
        self.targets = [labels[label] for label in frame["clase"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            features = self.transform(image.convert("RGB"))
        return features, self.targets[index]

