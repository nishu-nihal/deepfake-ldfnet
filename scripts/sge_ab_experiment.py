from pathlib import Path
import copy
import random

import numpy as np
import torch
import torch.nn as nn

from model.ldfnet import LDFNet
from training.dataloader import create_dataloader

ROOT = Path(__file__).resolve().parents[1]
SEED = 7
EPOCHS = 5


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def run_experiment(bypass_sge):
    seed_everything()
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    config_path = ROOT / "config.yaml"
    import yaml
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    data = config["data"]
    train_cfg = config["training"]

    train_loader = create_dataloader(
        str(ROOT / data["train_manifest"]),
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=0,
    )
    val_loader = create_dataloader(
        str(ROOT / data["val_manifest"]),
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    model = LDFNet(use_norm=True).to(device)
    hooks = []

    if bypass_sge:
        for module in model.basenet.modules():
            if module.__class__.__name__ == "SGE":
                hooks.append(
                    module.register_forward_hook(
                        lambda mod, inputs, output: inputs[0]
                    )
                )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()
    best_accuracy = 0.0
    best_loss = float("inf")

    label = "SGE_BYPASS" if bypass_sge else "BASELINE"
    print(f"\n=== {label} | device={device} ===")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device).long()
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            n = labels.size(0)
            train_loss += loss.item() * n
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_total += n

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        tp = fp = fn = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device).long()
                logits = model(images)
                loss = criterion(logits, labels)
                preds = logits.argmax(1)

                n = labels.size(0)
                val_loss += loss.item() * n
                val_correct += (preds == labels).sum().item()
                val_total += n
                tp += ((preds == 1) & (labels == 1)).sum().item()
                fp += ((preds == 1) & (labels == 0)).sum().item()
                fn += ((preds == 0) & (labels == 1)).sum().item()

        train_loss /= train_total
        train_acc = train_correct / train_total
        val_loss /= val_total
        val_acc = val_correct / val_total
        fake_recall = tp / (tp + fn) if tp + fn else 0.0

        best_accuracy = max(best_accuracy, val_acc)
        best_loss = min(best_loss, val_loss)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.3f} | "
            f"fake_recall={fake_recall:.3f}"
        )

    for hook in hooks:
        hook.remove()

    print(
        f"{label} SUMMARY | best_val_acc={best_accuracy:.3f} | "
        f"best_val_loss={best_loss:.4f}"
    )


if __name__ == "__main__":
    run_experiment(bypass_sge=False)
    run_experiment(bypass_sge=True)
