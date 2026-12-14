import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, roc_curve
from torchvision import transforms

from backend.services.rnap_vision_data import ManifestImages, image_manifest
from backend.services.ud8_latent_vae import ConvVAE
from experiments.common import DEVICE, SEED, fit, loader, options, save_json, seed

LATENT_DIM = 16
IMAGE_SIZE = 64


class Reconstruction:
    @staticmethod
    def scores(model, features):
        output, mean, log_variance = model(features)
        mse = (features - output).square().flatten(1).mean(1)
        kl = -0.5 * (1 + log_variance - mean.square() - log_variance.exp()).mean(1)
        return mse, kl, mean, output

    def loss(self, model, features, targets):
        mse, kl, _, _ = self.scores(model, features)
        return (mse + 0.001 * kl).mean()

    @torch.inference_mode()
    def __call__(self, model, batches):
        model.eval()
        loss, count = 0, 0
        for features, targets in batches:
            loss += self.loss(model, features.to(DEVICE), targets).item() * len(features)
            count += len(features)
        return {"loss": loss / count}


@torch.inference_mode()
def collect(model, batches):
    model.eval()
    errors, labels, latents = [], [], []
    for features, targets in batches:
        mse, _, mean, _ = Reconstruction.scores(model, features.to(DEVICE))
        errors.extend(mse.tolist())
        labels.extend(targets.tolist())
        latents.extend(mean.cpu().numpy())
    return np.asarray(errors), np.asarray(labels), np.asarray(latents)


@torch.inference_mode()
def figures(model, test, errors, labels, latents, report):
    fpr, tpr, _ = roc_curve(labels, errors)
    fig, axis = plt.subplots()
    axis.plot(fpr, tpr)
    axis.set(xlabel="False positive rate", ylabel="True positive rate")
    fig.savefig(report / "roc.png", dpi=160)
    plt.close(fig)
    coordinates = TSNE(perplexity=min(10, len(labels) - 1), random_state=SEED,
                       init="pca", learning_rate="auto").fit_transform(latents)
    fig, axis = plt.subplots()
    for label, name in ((0, "Normal"), (1, "Defect")):
        axis.scatter(*coordinates[labels == label].T, label=name)
    axis.legend()
    fig.savefig(report / "latent_tsne.png", dpi=160)
    plt.close(fig)
    indices = [np.flatnonzero(labels == label)[0] for label in (0, 1)]
    originals = torch.stack([test[index][0] for index in indices])
    outputs = model(originals.to(DEVICE))[0].cpu()
    fig, axes = plt.subplots(2, 2)
    for row, name in enumerate(("Normal", "Defect")):
        for col, image in enumerate((originals[row], outputs[row])):
            axes[row, col].imshow(image.permute(1, 2, 0))
            axes[row, col].set_title(f"{name} {'input' if col == 0 else 'reconstruction'}")
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(report / "reconstructions.png", dpi=160)
    plt.close(fig)


def main():
    args = options(30)
    seed()
    frame = image_manifest(args.root)
    transform = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor()])
    labels = {label: int(label != "good") for label in frame["clase"].unique()}
    datasets = {}
    for split in ("train", "val", "test"):
        subset = frame[frame["split"] == split]
        if split != "test":
            subset = subset[subset["clase"] == "good"]
        datasets[split] = ManifestImages(args.root, subset, transform, labels)
    batches = {split: loader(data, args.batch, split == "train") for split, data in datasets.items()}
    model = ConvVAE(LATENT_DIM).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = args.root / "models" / "checkpoints" / "ud8_vae.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = args.root / "experiments" / "results" / "ud8_vae"
    elapsed = fit(model, batches, args.epochs, optimizer, Reconstruction(),
                  lambda: torch.save({"state": model.state_dict(), "latent_dim": LATENT_DIM,
                                      "image_size": IMAGE_SIZE}, path),
                  report, lambda metrics: metrics["loss"])
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True)["state"])
    val_errors, _, _ = collect(model, batches["val"])
    threshold = float(np.quantile(val_errors, 0.95))
    errors, truth, latents = collect(model, batches["test"])
    predictions = errors > threshold
    pd.DataFrame({"label": truth, "error": errors, "predicted_defect": predictions}).to_csv(
        report / "predictions.csv", index=False)
    save_json(report / "metrics.json", {"seed": SEED, "training_seconds": elapsed,
              "threshold": threshold, "normal_train_images": len(datasets["train"]),
              "test": {"auroc": roc_auc_score(truth, errors),
                       "accuracy": float(np.mean(predictions == truth))}})
    figures(model, datasets["test"], errors, truth, latents, report)


if __name__ == "__main__":
    main()

