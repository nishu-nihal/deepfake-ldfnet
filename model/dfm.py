import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import DepthwiseSeparableConv


class DFM(nn.Module):
    """
    Dynamic Fusion Mechanism (DFM) of LDFnet.

    Inputs:
        local_feature:
            Local artifact features from BaseNet.
            Shape: [B, C, H, W]

        global_feature:
            Global texture features from GTR.
            Shape: [B, C, H, W]

    Structure:
        1. Pre-fusion:
           concatenate local and global features
           -> depthwise separable convolution

        2. Post-fusion:
           global features
           -> 1x1 convolution
           -> Softmax attention

           attention + fused features
           -> pointwise refinement
           -> average pooling
           -> LayerNorm
           -> ReLU
    """

    def __init__(self, channels: int = 64):
        super().__init__()

        if channels <= 0:
            raise ValueError("channels must be greater than 0.")

        self.channels = channels

        # ---------------------------------------------------------
        # Pre-fusion
        # ---------------------------------------------------------
        # Local feature:  C channels
        # Global feature: C channels
        # Concatenated feature: 2C channels
        self.pre_fusion = DepthwiseSeparableConv(
            in_channels=channels * 2,
            out_channels=channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # ---------------------------------------------------------
        # Post-fusion attention
        # ---------------------------------------------------------
        # Generate an attention score from the global feature.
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
        # LayerNorm is applied to the channel dimension after
        # converting [B, C, H, W] -> [B, H, W, C].
        self.layer_norm = nn.LayerNorm(channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, local_feature, global_feature):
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
                "local_feature and global_feature must have the same shape."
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
        # 2. POST-FUSION
        # =========================================================

        # Generate attention scores from global features.
        attention_scores = self.attention_conv(global_feature)

        # Softmax across the channel dimension.
        attention = F.softmax(
            attention_scores,
            dim=1,
        )

        # Apply the dynamically generated attention.
        attended_feature = fused_feature * attention

        # Pointwise feature refinement.
        refined_feature = self.pointwise_refinement(
            attended_feature
        )

        # Average pooling.
        pooled_feature = F.adaptive_avg_pool2d(
            refined_feature,
            output_size=1,
        )

        # [B, C, 1, 1] -> [B, 1, 1, C]
        pooled_feature = pooled_feature.permute(
            0, 2, 3, 1
        )

        # LayerNorm over channels.
        normalized_feature = self.layer_norm(
            pooled_feature
        )

        # ReLU activation.
        output = self.relu(normalized_feature)

        # Return [B, C, 1, 1]
        output = output.permute(
            0, 3, 1, 2
        )

        return output