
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
x = images.to(device)

with torch.no_grad():
    for i, layer in enumerate(model.basenet.layers):
        before = x.std().item()
        x = layer(x)
        after = x.std().item()
        print(
            f"Layer {i + 1:02d} ({layer.__class__.__name__}): "
            f"before={before:.6f}, after={after:.6f}"
        )
