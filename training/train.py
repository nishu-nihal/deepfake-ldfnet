
import sys
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.ldfnet import LDFNet
from model.sge import SGE
from training.dataloader import create_dataloader


def main():
    # Experiment flags
    use_norm = "--use-norm" in sys.argv
    sge_bypass = "--sge-bypass" in sys.argv

    config_path = PROJECT_ROOT / "config.yaml"

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Reproducibility
    seed = config["project"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    data_config = config["data"]
    train_config = config["training"]

    learning_rate = float(train_config["learning_rate"])

    # Unique filenames for the LR=0.0001 experiment
    if abs(learning_rate - 0.0001) < 1e-9:
        experiment_suffix = "lr1e4"
    else:
        experiment_suffix = "lr1e3"

    if sge_bypass and use_norm:
        checkpoint_name = (
            f"ldfnet_sge_bypass_bn_{experiment_suffix}.pth"
        )
        history_name = (
            f"training_history_sge_bypass_bn_{experiment_suffix}.csv"
        )
    elif sge_bypass:
        checkpoint_name = (
            f"ldfnet_sge_bypass_{experiment_suffix}.pth"
        )
        history_name = (
            f"training_history_sge_bypass_{experiment_suffix}.csv"
        )
    elif use_norm:
        checkpoint_name = (
            f"ldfnet_residual_bn_{experiment_suffix}.pth"
        )
        history_name = (
            f"training_history_residual_bn_{experiment_suffix}.csv"
        )
    else:
        checkpoint_name = (
            f"ldfnet_residual_{experiment_suffix}.pth"
        )
        history_name = (
            f"training_history_residual_{experiment_suffix}.csv"
        )

    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    output_dir = PROJECT_ROOT / config["evaluation"]["output_dir"]

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / checkpoint_name
    history_path = output_dir / history_name

    # Protect all previous experiment results
    if checkpoint_path.exists() or history_path.exists():
        raise FileExistsError(
            "This experiment's output already exists. "
            "No files were overwritten.\n"
            f"Checkpoint: {checkpoint_path}\n"
            f"History: {history_path}\n"
            "Choose a new experiment filename before rerunning."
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

    train_loader = create_dataloader(
        str(train_manifest),
        batch_size=train_config["batch_size"],
        shuffle=True,
        num_workers=train_config["num_workers"],
    )

    val_loader = create_dataloader(
        str(val_manifest),
        batch_size=train_config["batch_size"],
        shuffle=False,
        num_workers=train_config["num_workers"],
    )

    # Initialize a fresh model
    model = LDFNet(use_norm=use_norm)

    # Experimental SGE bypass in BaseNet only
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
        weight_decay=float(train_config["weight_decay"]),
    )

    print("\n========== TRAINING CONFIGURATION ==========")
    print(f"Experiment: LDFNet learning-rate experiment ({experiment_suffix})")
    print(f"BaseNet BatchNorm: {use_norm}")
    print(f"SGE bypass: {sge_bypass}")
    print(f"Learning rate: {learning_rate}")
    print(f"Weight decay: {train_config['weight_decay']}")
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
            "epoch,train_loss,train_accuracy,val_loss,val_accuracy\n"
        )

        for epoch in range(1, int(train_config["epochs"]) + 1):
            # ---------------- Training ----------------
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

            # ---------------- Validation ----------------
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

            print(
                f"Epoch {epoch}/{train_config['epochs']} | "
                f"train_loss={train_loss:.4f} | "
                f"train_acc={train_accuracy:.3f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_acc={val_accuracy:.3f}"
            )

            history_file.write(
                f"{epoch},{train_loss:.6f},{train_accuracy:.6f},"
                f"{val_loss:.6f},{val_accuracy:.6f}\n"
            )
            history_file.flush()

            # Save the checkpoint with the best validation loss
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
                        "learning_rate": learning_rate,
                        "architecture": (
                            "spatial_traceblock_gtr_norm_experiment"
                        ),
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
