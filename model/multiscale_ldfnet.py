import torch
import torch.nn as nn
import torch.nn.functional as F

from .basenet import BaseNet
from .gtr import GTR
from .layers import DepthwiseSeparableConv


class MultiScaleLDFNet(nn.Module):
    """
    Experimental multi-scale LDFNet-inspired architecture.

    Combines local artifact features from BaseNet and global
    texture features from GTR, followed by spatial pyramid pooling.

    Pyramid levels:
        1x1: global representation
        2x2: regional representation
        4x4: fine spatial representation

    This is a proposed research extension, not an exact
    reproduction of the published LDFNet architecture.
    """

    def __init__(
        self,
        in_channels=3,
        channels=64,
        num_classes=2,
        use_norm=False,
        attention_mode="sigmoid",
    ):
        super().__init__()

        if in_channels <= 0 or channels <= 0:
            raise ValueError("Channel counts must be positive.")

        if num_classes != 2:
            raise ValueError("Exactly two classes are required.")

        if attention_mode not in ("sigmoid", "softmax"):
            raise ValueError(
                "attention_mode must be 'sigmoid' or 'softmax'."
            )

        self.in_channels = in_channels
        self.channels = channels
        self.attention_mode = attention_mode

        # Local artifact extraction.
        self.basenet = BaseNet(
            in_channels=in_channels,
            channels=channels,
            use_norm=use_norm,
        )

        # Global texture extraction.
        self.gtr = GTR(
            in_channels=in_channels,
            channels=channels,
        )

        self.gtr_norm = nn.BatchNorm2d(channels)

        # Local-global feature combination.
        self.feature_fusion = DepthwiseSeparableConv(
            in_channels=channels * 2,
            out_channels=channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # Attention generated from global texture features.
        self.attention_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
        )

        # Spatial pyramid levels.
        self.pyramid_sizes = (1, 2, 4)

        total_bins = sum(size * size for size in self.pyramid_sizes)

        self.classifier = nn.Sequential(
            nn.Linear(channels * total_bins, channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(channels * 2, num_classes),
        )

    def forward(self, x):
        if x.dim() != 4:
            raise ValueError(
                "Expected input shape [B, C, H, W]."
            )

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels."
            )

        # Extract local and global representations.
        local_feature = self.basenet(x)

        global_feature = self.gtr(x)
        global_feature = self.gtr_norm(global_feature)

        # Combine local and global features.
        combined = torch.cat(
            [local_feature, global_feature],
            dim=1,
        )

        fused = self.feature_fusion(combined)

        # Generate channel attention.
        attention_scores = self.attention_conv(global_feature)

        if self.attention_mode == "softmax":
            attention = F.softmax(attention_scores, dim=1)
        else:
            attention = torch.sigmoid(attention_scores)

        attended = fused * attention

        # Spatial pyramid pooling.
        pyramid_features = []

        for size in self.pyramid_sizes:
            pooled = F.adaptive_avg_pool2d(
                attended,
                output_size=(size, size),
            )
            pyramid_features.append(pooled.flatten(start_dim=1))

        # Concatenate multi-scale representations.
        multi_scale_features = torch.cat(
            pyramid_features,
            dim=1,
        )

        return self.classifier(multi_scale_features)
