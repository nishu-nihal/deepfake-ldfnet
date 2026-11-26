import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.ldfnet import LDFNet
from model.multiscale_ldfnet import MultiScaleLDFNet
from training.dataloader import create_dataloader


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate an LDFNet-family checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        default="ldfnet_softmax_controlled_softmax_sge_no_bn.pth",
        help="Checkpoint filename inside the checkpoints directory.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the YAML evaluation configuration.",
    )
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Dataset split to evaluate.")
    args = parser.parse_args()

    config_path = ROOT / args.config

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    manifest_key = "val_manifest" if args.split == "val" else "test_manifest"
    manifest = ROOT / config["data"][manifest_key]

    checkpoint_path = ROOT / "checkpoints" / args.checkpoint

    output_dir = ROOT / config["evaluation"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / (
        f"{args.split}_results_{checkpoint_path.stem}.csv"
    )

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print(f"Device: {device}")

    if not manifest.is_file():
        raise FileNotFoundError(f"Test manifest not found: {manifest}")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    attention_mode = checkpoint.get("attention_mode", "softmax")
    use_norm = checkpoint.get("use_norm", False)
    sge_bypass = checkpoint.get("sge_bypass", False)
    use_normalization = checkpoint.get("normalize", False)

    if sge_bypass:
        raise ValueError(
            "This evaluation script expects the standard SGE architecture."
        )

    print(f"Checkpoint: {checkpoint_path.name}")
    print(f"Experiment: {checkpoint.get('experiment_name', 'unknown')}")
    print(f"Best epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Validation accuracy: {checkpoint.get('val_accuracy', 'unknown')}")
    print(f"Attention mode: {attention_mode}")
    print(f"BatchNorm: {use_norm}")
    print(f"SGE bypass: {sge_bypass}")

    architecture = checkpoint.get("architecture", "ldfnet")
    print(f"Architecture: {architecture}")

    if architecture == "multiscale":
        model = MultiScaleLDFNet(
            use_norm=use_norm,
            attention_mode=attention_mode,
        )
    elif architecture == "ldfnet":
        model = LDFNet(
            use_norm=use_norm,
            attention_mode=attention_mode,
        )
    else:
        raise ValueError(
            f"Unsupported checkpoint architecture: {architecture}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    evaluation_operations = [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ]

    if use_normalization:
        evaluation_operations.append(
            transforms.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            )
        )

    evaluation_transform = transforms.Compose(evaluation_operations)

    print(f"Input normalization: {use_normalization}")

    loader = create_dataloader(
        manifest_path=str(manifest),
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0,
        transform=evaluation_transform,
    )

    actual = []
    predicted = []
    fake_probs = []

    with torch.inference_mode():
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
    precision = precision_score(
        actual, predicted, zero_division=0
    )
    recall = recall_score(
        actual, predicted, zero_division=0
    )
    f1 = f1_score(
        actual, predicted, zero_division=0
    )
    auc = roc_auc_score(actual, fake_probs)

    matrix = confusion_matrix(actual, predicted, labels=[0, 1])

    print(f"\n========== {args.split.upper()} RESULTS ==========")
    print(f"{args.split.capitalize()} samples: {len(actual)}")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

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

    results = pd.DataFrame({
        "actual_label": actual,
        "predicted_label": predicted,
        "fake_probability": fake_probs,
    })

    print("\nFake probability by actual class:")
    print(
        results.groupby("actual_label")["fake_probability"]
        .agg(["count", "mean", "min", "max"])
        .rename(index={0: "Real", 1: "Fake"})
    )

    results.to_csv(results_path, index=False)

    print(f"\nResults saved: {results_path}")
    print("Evaluation complete.")


if __name__ == "__main__":
    main()
