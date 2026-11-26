
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import DepthwiseSeparableConv


class DFM(nn.Module):
    """
    Dynamic Fusion Mechanism (DFM) of LDFNet.

    Supports two experimental attention modes:
        - sigmoid: Independent channel attention values in [0, 1].
        - softmax: Channel attention normalized across dimension 1.

    Default: sigmoid

    The attention mode does not add or change trainable parameters,
    preserving compatibility with existing checkpoints.
    """

    def __init__(
        self,
        channels: int = 64,
        attention_mode: str = "sigmoid",
    ):
        super().__init__()

        if channels <= 0:
            raise ValueError("channels must be greater than 0.")

        if attention_mode not in ("sigmoid", "softmax"):
            raise ValueError(
                "attention_mode must be either 'sigmoid' or 'softmax'."
            )

        self.channels = channels
        self.attention_mode = attention_mode

        # ---------------------------------------------------------
        # Pre-fusion
        # ---------------------------------------------------------
        self.pre_fusion = DepthwiseSeparableConv(
            in_channels=channels * 2,
            out_channels=channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # ---------------------------------------------------------
        # Attention generation
        # ---------------------------------------------------------
        self.attention_conv = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        # ---------------------------------------------------------
        # Pointwise refinement
        # ---------------------------------------------------------
        self.pointwise_refinement = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )

        # ---------------------------------------------------------
        # Final normalization
        # ---------------------------------------------------------
        self.layer_norm = nn.LayerNorm(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, local_feature, global_feature):

        # ---------------------------------------------------------
        # Input validation
        # ---------------------------------------------------------
        if local_feature.dim() != 4:
            raise ValueError(
                "local_feature must have shape [B, C, H, W]."
            )

        if global_feature.dim() != 4:
            raise ValueError(
                "global_feature must have shape [B, C, H, W]."
            )

        if local_feature.shape != global_feature.shape:
            raise ValueError(
                "local_feature and global_feature must have "
                "the same shape."
            )

        if local_feature.shape[1] != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels, "
                f"but received {local_feature.shape[1]}."
            )

        # =========================================================
        # 1. PRE-FUSION
        # =========================================================
        fused_input = torch.cat(
            [local_feature, global_feature],
            dim=1,
        )

        fused_feature = self.pre_fusion(fused_input)

        # =========================================================
        # 2. ATTENTION GENERATION
        # =========================================================
        attention_scores = self.attention_conv(global_feature)

        if self.attention_mode == "softmax":
            attention = F.softmax(
                attention_scores,
                dim=1,
            )
        else:
            attention = torch.sigmoid(attention_scores)

        # Apply attention to fused features.
        attended_feature = fused_feature * attention

        # =========================================================
        # 3. FEATURE REFINEMENT
        # =========================================================
        refined_feature = self.pointwise_refinement(
            attended_feature
        )

        # =========================================================
        # 4. GLOBAL AVERAGE POOLING
        # =========================================================
        pooled_feature = F.adaptive_avg_pool2d(
            refined_feature,
            output_size=1,
        )

        # [B, C, 1, 1] -> [B, 1, 1, C]
        pooled_feature = pooled_feature.permute(
            0, 2, 3, 1
        )

        # =========================================================
        # 5. LAYER NORMALIZATION AND ACTIVATION
        # =========================================================
        normalized_feature = self.layer_norm(
            pooled_feature
        )

        output = self.relu(normalized_feature)

        # [B, 1, 1, C] -> [B, C, 1, 1]
        output = output.permute(
            0, 3, 1, 2
        )

        return output
