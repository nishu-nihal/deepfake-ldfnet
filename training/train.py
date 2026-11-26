import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.ldfnet import LDFNet
from model.multiscale_ldfnet import MultiScaleLDFNet
from model.sge import SGE
from training.dataloader import create_dataloader


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an LDFNet deepfake detection experiment."
    )
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to the YAML training configuration."
    )
    parser.add_argument(
        "--architecture",
        choices=["ldfnet", "multiscale"],
        default="ldfnet",
        help="Model architecture to train.",
    )
    parser.add_argument(
        "--attention-mode",
        choices=["softmax", "sigmoid"],
        default="softmax",
    )
    parser.add_argument("--use-norm", action="store_true")
    parser.add_argument("--sge-bypass", action="store_true")
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Enable mild data augmentation for training images only.",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize RGB channels to approximately [-1, 1].",
    )
    parser.add_argument("--lr-scheduler", action="store_true",
                        help="Enable ReduceLROnPlateau scheduling.")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Override the configured initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=None,
                        help="Override the configured weight decay.")
    return parser.parse_args()


def main():
    args = parse_args()

    use_norm = args.use_norm
    sge_bypass = args.sge_bypass
    attention_mode = args.attention_mode
    architecture = args.architecture
    experiment_name = args.experiment_name.strip()
    use_augmentation = args.augment
    use_normalization = args.normalize
    use_lr_scheduler = args.lr_scheduler

    if not experiment_name or any(
        character not in
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for character in experiment_name
    ):
        raise ValueError(
            "Experiment name may contain only letters, numbers, "
            "underscores, and hyphens."
        )

    config_path = PROJECT_ROOT / args.config

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    seed = int(config["project"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    data_config = config["data"]
    train_config = config["training"]

    learning_rate = (
        float(args.learning_rate)
        if args.learning_rate is not None
        else float(train_config["learning_rate"])
    )
    if learning_rate <= 0:
        raise ValueError("Learning rate must be greater than zero.")
    weight_decay = (
        float(args.weight_decay)
        if args.weight_decay is not None
        else float(train_config["weight_decay"])
    )
    if weight_decay < 0:
        raise ValueError("Weight decay cannot be negative.")

    variant = "sge_bypass" if sge_bypass else "sge"
    normalization = "bn" if use_norm else "no_bn"
    augmentation = "_aug" if use_augmentation else ""
    normalization_suffix = "_norm" if use_normalization else ""
    scheduler_suffix = "_plateau" if use_lr_scheduler else ""
    weight_decay_suffix = (
        f"_wd{weight_decay:g}"
        if args.weight_decay is not None
        else ""
    )

    experiment_suffix = (
        f"{experiment_name}_{attention_mode}_{variant}_"
        f"{normalization}{augmentation}{normalization_suffix}"
        f"{scheduler_suffix}{weight_decay_suffix}"
    )

    checkpoint_name = f"ldfnet_{experiment_suffix}.pth"
    history_name = f"training_history_{experiment_suffix}.csv"

    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    output_dir = PROJECT_ROOT / config["evaluation"]["output_dir"]

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / checkpoint_name
    history_path = output_dir / history_name

    if checkpoint_path.exists() or history_path.exists():
        raise FileExistsError(
            "This experiment's output already exists. "
            "No files were overwritten.\n"
            f"Checkpoint: {checkpoint_path}\n"
            f"History: {history_path}\n"
            "Choose a different --experiment-name."
        )

    train_manifest = PROJECT_ROOT / data_config["train_manifest"]
    val_manifest = PROJECT_ROOT / data_config["val_manifest"]

    if not train_manifest.is_file():
        raise FileNotFoundError(
            f"Training manifest not found: {train_manifest}"
        )

    if not val_manifest.is_file():
        raise FileNotFoundError(
            f"Validation manifest not found: {val_manifest}"
        )

    train_operations = [transforms.Resize((256, 256))]

    if use_augmentation:
        train_operations.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ])

    train_operations.append(transforms.ToTensor())

    if use_normalization:
        train_operations.append(
            transforms.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            )
        )

    train_transform = transforms.Compose(train_operations)

    val_operations = [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ]

    if use_normalization:
        val_operations.append(
            transforms.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            )
        )

    val_transform = transforms.Compose(val_operations)

    train_loader = create_dataloader(
        str(train_manifest),
        batch_size=train_config["batch_size"],
        shuffle=True,
        num_workers=train_config["num_workers"],
        transform=train_transform,
    )

    val_loader = create_dataloader(
        str(val_manifest),
        batch_size=train_config["batch_size"],
        shuffle=False,
        num_workers=train_config["num_workers"],
        transform=val_transform,
    )

    if architecture == "multiscale":
        model = MultiScaleLDFNet(
            use_norm=use_norm,
            attention_mode=attention_mode,
        )
    else:
        model = LDFNet(
            use_norm=use_norm,
            attention_mode=attention_mode,
        )

    if sge_bypass:
        model.basenet.layers = nn.Sequential(
            *(
                nn.Identity() if isinstance(layer, SGE) else layer
                for layer in model.basenet.layers
            )
        )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    scheduler = None
    if use_lr_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5,
            patience=2, min_lr=1e-6,
        )

    print("\n========== TRAINING CONFIGURATION ==========")
    print(f"Experiment: {experiment_name}")
    print(f"Attention mode: {attention_mode}")
    print(f"BaseNet BatchNorm: {use_norm}")
    print(f"SGE bypass: {sge_bypass}")
    print(f"Data augmentation: {use_augmentation}")
    print(f"LR scheduler: {use_lr_scheduler}")
    print(f"Learning rate: {learning_rate}")
    print(f"Weight decay: {weight_decay}")
    print(f"Random seed: {seed}")
    print(f"Device: {device}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Configured epochs: {train_config['epochs']}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"History: {history_path}")
    print("=============================================\n")

    best_val_loss = float("inf")
    patience = int(train_config["early_stopping_patience"])
    epochs_without_improvement = 0

    with history_path.open("w", encoding="utf-8") as history_file:
        history_file.write(
            "epoch,train_loss,train_accuracy,val_loss,val_accuracy,learning_rate\n"
        )

        for epoch in range(1, int(train_config["epochs"]) + 1):
            model.train()

            train_loss_sum = 0.0
            train_correct = 0
            train_total = 0

            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device).long()

                optimizer.zero_grad()

                logits = model(images)
                loss = criterion(logits, labels)

                loss.backward()
                optimizer.step()

                batch_size = labels.size(0)
                train_loss_sum += loss.item() * batch_size
                train_correct += (
                    (logits.argmax(dim=1) == labels).sum().item()
                )
                train_total += batch_size

            if train_total == 0:
                raise RuntimeError("Training dataset is empty.")

            train_loss = train_loss_sum / train_total
            train_accuracy = train_correct / train_total

            model.eval()

            val_loss_sum = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.to(device).long()

                    logits = model(images)
                    loss = criterion(logits, labels)

                    batch_size = labels.size(0)
                    val_loss_sum += loss.item() * batch_size
                    val_correct += (
                        (logits.argmax(dim=1) == labels).sum().item()
                    )
                    val_total += batch_size

            if val_total == 0:
                raise RuntimeError("Validation dataset is empty.")

            val_loss = val_loss_sum / val_total
            val_accuracy = val_correct / val_total

            if scheduler is not None:
                scheduler.step(val_loss)

            print(
                f"Epoch {epoch}/{train_config['epochs']} | "
                f"train_loss={train_loss:.4f} | "
                f"train_acc={train_accuracy:.3f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_acc={val_accuracy:.3f}"
            )

            current_lr = optimizer.param_groups[0]["lr"]

            history_file.write(
                f"{epoch},{train_loss:.6f},{train_accuracy:.6f},"
                f"{val_loss:.6f},{val_accuracy:.6f},{current_lr:.8f}\n"
            )
            history_file.flush()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0

                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": val_loss,
                        "val_accuracy": val_accuracy,
                        "use_norm": use_norm,
                        "sge_bypass": sge_bypass,
                        "use_augmentation": use_augmentation,
                        "normalize": use_normalization,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "lr_scheduler": "ReduceLROnPlateau" if scheduler else "none",
                        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                        "weight_decay": weight_decay,
                        "attention_mode": attention_mode,
                        "seed": seed,
                        "experiment_name": experiment_name,
                        "batch_size": int(train_config["batch_size"]),
                        "configured_epochs": int(train_config["epochs"]),
                        "architecture": architecture,
                        "model_class": type(model).__name__,
                    },
                    checkpoint_path,
                )

                print("  Saved best checkpoint.")
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print(
                    "Early stopping: validation loss did not improve."
                )
                break

    print("\nTraining complete.")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Checkpoint saved: {checkpoint_path}")
    print(f"History saved: {history_path}")


if __name__ == "__main__":
    main()
