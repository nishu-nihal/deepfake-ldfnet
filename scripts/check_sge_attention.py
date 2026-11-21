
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

def inspect_attention(module, inputs, output):
    x = inputs[0]
    b, c, h, w = x.shape
    grouped = x.view(b, module.groups, module.group_channels, h, w)
    global_feature = grouped.mean(dim=(3, 4), keepdim=True)
    coefficient = (grouped * global_feature).sum(dim=2)
    mean = coefficient.mean(dim=(2, 3), keepdim=True)
    std = coefficient.std(dim=(2, 3), keepdim=True, unbiased=False)
    normalized = (coefficient - mean) / (std + 1e-5)
    attention = torch.sigmoid(
        normalized * module.weight + module.bias
    )
    print(
        f"mean={attention.mean().item():.4f}, "
        f"std={attention.std().item():.4f}, "
        f"min={attention.min().item():.4f}, "
        f"max={attention.max().item():.4f}, "
        f"near_0.5={((attention > 0.45) & (attention < 0.55)).float().mean().item():.1%}"
    )

handles = []
for layer in model.basenet.layers:
    if layer.__class__.__name__ == "SGE":
        handles.append(layer.register_forward_hook(inspect_attention))

with torch.no_grad():
    model.basenet(x)

for handle in handles:
    handle.remove()
