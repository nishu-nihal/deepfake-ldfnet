import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.ldfnet import LDFNet
from training.dataloader import create_dataloader


def evaluate_checkpoint(name, checkpoint_path, attention_mode, loader, device, output_dir):

    print(f"\n========== {name.upper()} ATTENTION ==========")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    use_norm = checkpoint.get("use_norm", False)

    if checkpoint.get("sge_bypass", False):
        raise ValueError(
            f"{name}: SGE-bypass checkpoint is not supported "
            "by this comparison script."
        )

    model = LDFNet(
        use_norm=use_norm,
        attention_mode=attention_mode,
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    actual = []
    predicted = []
    fake_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)

            actual.extend(labels.cpu().tolist())
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
            fake_probs.extend(probabilities[:, 1].cpu().tolist())

    if not actual:
        raise RuntimeError("Test dataset is empty.")

    accuracy = accuracy_score(actual, predicted)
    precision = precision_score(actual, predicted, zero_division=0)
    recall = recall_score(actual, predicted, zero_division=0)
    f1 = f1_score(actual, predicted, zero_division=0)

    matrix = confusion_matrix(actual, predicted, labels=[0, 1])

    print(f"Checkpoint: {checkpoint_path.name}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Test samples: {len(actual)}")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(matrix)

    print("\nClassification report:")
    print(
        classification_report(
            actual,
            predicted,
            labels=[0, 1],
            target_names=["Real", "Fake"],
            zero_division=0,
        )
    )

    predictions = pd.DataFrame({
        "actual_label": actual,
        "predicted_label": predicted,
        "fake_probability": fake_probs,
    })

    predictions.to_csv(
        output_dir / f"{name}_predictions.csv",
        index=False,
    )

    return {
        "attention": name,
        "checkpoint": checkpoint_path.name,
        "test_samples": len(actual),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }


def main():

    with (ROOT / "config.yaml").open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    manifest = ROOT / config["data"]["test_manifest"]

    experiments = [
        (
            "softmax",
            ROOT / "checkpoints" / "ldfnet_residual_20epochs.pth",
            "softmax",
        ),
        (
            "sigmoid",
            ROOT / "checkpoints" / "ldfnet_residual_sigmoid_20epochs.pth",
            "sigmoid",
        ),
        (
            "softmax_controlled",
            ROOT / "checkpoints" / "ldfnet_softmax_controlled_softmax_sge_no_bn.pth",
            "softmax",
        ),
        (
            "scheduler",
            ROOT / "checkpoints" / "ldfnet_scheduler_softmax_sge_no_bn_plateau.pth",
            "softmax",
        ),
        (
            "low_lr",
            ROOT / "checkpoints" / "ldfnet_low_lr_softmax_sge_no_bn_plateau.pth",
            "softmax",
        ),
        (
            "scheduler_bn",
            ROOT / "checkpoints" / "ldfnet_scheduler_bn_softmax_sge_bn_plateau.pth",
            "softmax",
        ),
    ]

    for _, checkpoint_path, _ in experiments:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

    if not manifest.is_file():
        raise FileNotFoundError(
            f"Test manifest not found: {manifest}"
        )

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print(f"Device: {device}")
    print(f"Test manifest: {manifest}")

    loader = create_dataloader(
        manifest_path=str(manifest),
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    output_dir = ROOT / "outputs" / "attention_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for name, checkpoint_path, attention_mode in experiments:
        result = evaluate_checkpoint(
            name,
            checkpoint_path,
            attention_mode,
            loader,
            device,
            output_dir,
        )
        results.append(result)

    summary = pd.DataFrame(results)

    summary.to_csv(
        output_dir / "attention_comparison_summary.csv",
        index=False,
    )

    print("\n========== FINAL COMPARISON ==========")
    print(summary.to_string(index=False))

    print(f"\nResults saved in: {output_dir}")
    print("Comparison complete.")


if __name__ == "__main__":
    main()
