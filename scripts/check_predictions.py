
from pathlib import Path

import torch
import yaml
import pandas as pd
from sklearn.metrics import confusion_matrix
from model.ldfnet import LDFNet
from training.dataloader import create_dataloader

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

checkpoint_path = ROOT / "checkpoints/ldfnet_bn_experiment.pth"

checkpoint = torch.load(
    checkpoint_path, map_location=DEVICE, weights_only=False
)

model = LDFNet(use_norm=checkpoint.get("use_norm", False)).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

config = yaml.safe_load((ROOT / "config.yaml").read_text())

for split in ["train", "val"]:
    manifest = ROOT / config["data"][f"{split}_manifest"]
    loader = create_dataloader(
        str(manifest), batch_size=4, shuffle=False, num_workers=0
    )

    actual, predicted = [], []
    fake_probs = []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(DEVICE))
            probs = torch.softmax(logits, dim=1)

            actual.extend(labels.tolist())
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
            fake_probs.extend(probs[:, 1].cpu().tolist())

    print(f"\n{split.upper()}:")
    print("Actual counts [Real, Fake]:",
          pd.Series(actual).value_counts().sort_index().to_dict())
    print("Predicted counts [Real, Fake]:",
          pd.Series(predicted).value_counts().sort_index().to_dict())
    print("Confusion matrix:")
    print(confusion_matrix(actual, predicted, labels=[0, 1]))
    print("Mean fake probability by actual class:")
    for label, name in [(0, "Real"), (1, "Fake")]:
        scores = [p for y, p in zip(actual, fake_probs) if y == label]
        print(f"  {name}: {sum(scores) / len(scores):.4f}")
