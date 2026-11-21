
from pathlib import Path

import torch
from training.dataloader import create_dataloader
from model.ldfnet import LDFNet

ROOT = Path(__file__).resolve().parents[1]
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

checkpoint = torch.load(
    ROOT / "checkpoints/ldfnet_bn_experiment.pth",
    map_location=device,
    weights_only=False,
)

model = LDFNet(use_norm=checkpoint.get("use_norm", False)).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

loader = create_dataloader(
    str(ROOT / "datasets/ffpp/manifests/train.csv"),
    batch_size=4,
    shuffle=False,
)
images, _ = next(iter(loader))
images = images.to(device)

with torch.no_grad():
    normal = model.basenet(images)

    sge_modules = [
        layer for layer in model.basenet.layers
        if layer.__class__.__name__ == "SGE"
    ]

    for layer in sge_modules:
        layer.forward = lambda x: x

    bypassed = model.basenet(images)

print(f"Normal BaseNet std: {normal.std().item():.10f}")
print(f"SGE-bypassed BaseNet std: {bypassed.std().item():.10f}")
