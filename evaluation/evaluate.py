
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import yaml

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# ---------------------------------------------------------
# 1. Add project root to Python import path
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.ldfnet import LDFNet
from model.sge import SGE
from training.dataloader import create_dataloader


def main():
    # -----------------------------------------------------
    # 2. Load configuration
    # -----------------------------------------------------
    config_path = ROOT / "config.yaml"

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    manifest = ROOT / config["data"]["test_manifest"]

    checkpoint_path = (
        ROOT / "checkpoints" / "ldfnet_sge_bypass_bn_full.pth"
    )

    output_dir = ROOT / config["evaluation"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "test_results_sge_bypass_bn.csv"

    # -----------------------------------------------------
    # 3. Select device
    # -----------------------------------------------------
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # -----------------------------------------------------
    # 4. Check required files
    # -----------------------------------------------------
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Test manifest not found: {manifest}"
        )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    # -----------------------------------------------------
    # 5. Load checkpoint
    # -----------------------------------------------------
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    use_norm = checkpoint.get("use_norm", False)
    sge_bypass = checkpoint.get("sge_bypass", False)

    print(f"Checkpoint: {checkpoint_path.name}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Validation loss: {checkpoint.get('val_loss', 'unknown')}")
    print(f"SGE bypass: {sge_bypass}")
    print(f"BaseNet BatchNorm: {use_norm}")

    if not sge_bypass:
        raise ValueError(
            "The selected checkpoint does not record sge_bypass=True. "
            "Verify that the SGE-bypass checkpoint was trained correctly."
        )

    # -----------------------------------------------------
    # 6. Recreate the matching model architecture
    # -----------------------------------------------------
    model = LDFNet(use_norm=use_norm)

    # SGE layers in BaseNet were replaced with Identity layers
    # during the bypass experiment. Recreate that structure.
    model.basenet.layers = nn.Sequential(
        *(
            nn.Identity() if isinstance(layer, SGE) else layer
            for layer in model.basenet.layers
        )
    )

    model = model.to(device)

    try:
        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            "Checkpoint and current model architecture do not match. "
            "Confirm that the model implementation has not changed "
            "since this checkpoint was trained."
        ) from exc

    model.eval()

    # -----------------------------------------------------
    # 7. Create test data loader
    # -----------------------------------------------------
    loader = create_dataloader(
        manifest_path=str(manifest),
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    # -----------------------------------------------------
    # 8. Run inference
    # -----------------------------------------------------
    actual = []
    predicted = []
    fake_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)
            predictions = logits.argmax(dim=1)

            actual.extend(labels.cpu().tolist())
            predicted.extend(predictions.cpu().tolist())
            fake_probs.extend(
                probabilities[:, 1].cpu().tolist()
            )

    if not actual:
        raise RuntimeError("Test dataset is empty.")

    # -----------------------------------------------------
    # 9. Calculate metrics
    # -----------------------------------------------------
    accuracy = accuracy_score(actual, predicted)

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1],
    )

    report = classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0,
    )

    # -----------------------------------------------------
    # 10. Display evaluation results
    # -----------------------------------------------------
    print("\n========== TEST RESULTS ==========")
    print(f"Test samples: {len(actual)}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(matrix)

    print("\nClassification report (0=Real, 1=Fake):")
    print(report)

    results = pd.DataFrame({
        "actual_label": actual,
        "predicted_label": predicted,
        "fake_probability": fake_probs,
    })

    print("\nFake probability summary by actual class:")
    print(
        results.groupby("actual_label")["fake_probability"]
        .agg(["count", "mean", "min", "max"])
        .rename(index={0: "Real", 1: "Fake"})
    )

    print("\nFirst 10 predictions:")
    print(results.head(10).to_string(index=False))

    # -----------------------------------------------------
    # 11. Save predictions
    # -----------------------------------------------------
    results.to_csv(results_path, index=False)

    print(f"\nPrediction results saved: {results_path}")
    print("Evaluation complete.")


if __name__ == "__main__":
    main()
