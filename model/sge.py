import torch
import torch.nn as nn


class SGE(nn.Module):
    """
    Spatial Group-wise Enhance (SGE).

    The module divides the input feature map into channel groups,
    computes a global feature for each group, measures the similarity
    between the global feature and each spatial feature, normalizes
    the resulting coefficients, and uses sigmoid attention to enhance
    important spatial regions.

    Input:
        x: Tensor of shape [B, C, H, W]

    Output:
        Tensor of shape [B, C, H, W]
    """

    def __init__(self, channels: int, groups: int = 8):
        super().__init__()

        if channels <= 0:
            raise ValueError("channels must be greater than 0.")

        if groups <= 0:
            raise ValueError("groups must be greater than 0.")

        if channels % groups != 0:
            raise ValueError(
                f"channels ({channels}) must be divisible by "
                f"groups ({groups})."
            )

        self.channels = channels
        self.groups = groups
        self.group_channels = channels // groups

        # Learnable scale and bias applied to the normalized
        # spatial coefficients.
        self.weight = nn.Parameter(
            torch.ones(1, groups, 1, 1)
        )

        self.bias = nn.Parameter(
            torch.zeros(1, groups, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape

        # ---------------------------------------------------------
        # 1. Divide channels into groups
        # ---------------------------------------------------------
        # [B, C, H, W]
        #        ↓
        # [B, G, C/G, H, W]
        x_grouped = x.view(
            batch_size,
            self.groups,
            self.group_channels,
            height,
            width,
        )

        # ---------------------------------------------------------
        # 2. Compute the global feature for each group
        # ---------------------------------------------------------
        # Average over spatial dimensions.
        #
        # [B, G, C/G, H, W]
        #             ↓
        # [B, G, C/G, 1, 1]
        global_feature = x_grouped.mean(
            dim=(3, 4),
            keepdim=True,
        )

        # ---------------------------------------------------------
        # 3. Compute local/global similarity
        # ---------------------------------------------------------
        # Dot product between the global feature vector and
        # each local feature vector.
        #
        # Result:
        # [B, G, H, W]
        coefficient = (
            x_grouped * global_feature
        ).sum(dim=2)

        # ---------------------------------------------------------
        # 4. Normalize coefficients spatially
        # ---------------------------------------------------------
        mean = coefficient.mean(
            dim=(2, 3),
            keepdim=True,
        )

        std = coefficient.std(
            dim=(2, 3),
            keepdim=True,
            unbiased=False,
        )

        normalized = (
            coefficient - mean
        ) / (std + 1e-5)

        # ---------------------------------------------------------
        # 5. Learnable scaling and bias
        # ---------------------------------------------------------
        normalized = (
            normalized * self.weight
            + self.bias
        )

        # ---------------------------------------------------------
        # 6. Convert coefficients into attention values
        # ---------------------------------------------------------
        attention = torch.sigmoid(normalized)

        # ---------------------------------------------------------
        # 7. Apply attention to the original grouped features
        # ---------------------------------------------------------
        enhanced = (
            x_grouped
            * attention.unsqueeze(2)
        )

        # ---------------------------------------------------------
        # 8. Restore original shape
        # ---------------------------------------------------------
        output = enhanced.view(
            batch_size,
            channels,
            height,
            width,
        )

        return output