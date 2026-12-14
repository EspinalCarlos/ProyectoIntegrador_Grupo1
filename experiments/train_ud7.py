import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from timm.data import create_transform, resolve_model_data_config
from torch import nn

from backend.services.rnap_vision_data import ManifestImages, image_manifest
from backend.services.ud7_transfer_lora import BACKBONE, build_classifier
from experiments.common import DEVICE, SEED, fit, loader, options, parameter_counts, save_json


class Classification:
    loss_function = nn.CrossEntropyLoss()

    def loss(self, model, features, targets):
        return self.loss_function(model(features), targets)

    @torch.inference_mode()
    def __call__(self, model, batches):
        model.eval()
        labels, predictions, losses = [], [], []
        for features, targets in batches:
            logits = model(features.to(DEVICE))
            losses.append(self.loss_function(logits, targets.to(DEVICE)).item() * len(targets))
            labels.extend(targets.tolist())
            predictions.extend(logits.argmax(1).tolist())
        return {"loss": sum(losses) / len(labels),
                "macro_f1": f1_score(labels, predictions, labels=np.unique(labels),
                                     average="macro", zero_division=0),
                "accuracy": accuracy_score(labels, predictions)}


def main():
    args = options(12)
    frame = image_manifest(args.root)
    classes = sorted(frame["clase"].unique())
    labels = {name: index for index, name in enumerate(classes)}
    for variant in ("transfer", "lora"):
        from experiments.common import seed
        seed()
        model = build_classifier(len(classes), variant).to(DEVICE)
        base = model.get_base_model() if variant == "lora" else model
        config = resolve_model_data_config(base)
        batches = {}
        for split in ("train", "val", "test"):
            transform = create_transform(**config, is_training=split == "train",
                                         **({"hflip": 0.0} if split == "train" else {}))
            dataset = ManifestImages(args.root, frame[frame["split"] == split], transform, labels)
            batches[split] = loader(dataset, args.batch, split == "train")
        report = args.root / "experiments" / "results" / f"ud7_{variant}"
        path = args.root / "models" / "checkpoints" / f"ud7_{variant}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)

        def schedule(epoch):
            model.requires_grad_(True)
            if epoch < 5:
                model.requires_grad_(False)
                model.head.requires_grad_(True)
                if epoch >= 3:
                    model.blocks[-2:].requires_grad_(True)
                    model.norm.requires_grad_(True)

        def save():
            if variant == "lora":
                model.save_pretrained(path.with_suffix(""), safe_serialization=True)
            else:
                torch.save({"state": model.state_dict(), "classes": classes,
                            "backbone": BACKBONE}, path)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4 if variant == "transfer" else 3e-4)
        evaluator = Classification()
        elapsed = fit(model, batches, args.epochs, optimizer, evaluator, save, report,
                      lambda metrics: -metrics["macro_f1"], schedule if variant == "transfer" else None)
        counts = parameter_counts(model)
        if variant == "lora":
            from peft import PeftModel
            base = build_classifier(len(classes), "transfer")
            model = PeftModel.from_pretrained(base, path.with_suffix("")).to(DEVICE)
        else:
            model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True)["state"])
        save_json(report / "metrics.json",
                  {"seed": SEED, "variant": variant, "backbone": BACKBONE, "classes": classes,
                   "transform": config, "training_seconds": elapsed, **counts,
                   "epochs": args.epochs, "batch": args.batch, "test": evaluator(model, batches["test"])})
        del model, base, optimizer


if __name__ == "__main__":
    main()

