import torch
import torch.nn as nn
from torchvision import models


class ImageEncoder(nn.Module):
    """
    DenseNet121 image encoder.

    Input:
        [B, 3, 224, 224]

    Output:
        [B, 1024]
    """

    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            models.DenseNet121_Weights.DEFAULT
            if pretrained
            else None
        )

        backbone = models.densenet121(weights=weights)

        self.features = backbone.features

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.output_dim = 1024

    def forward(self, x):

        x = self.features(x)

        x = torch.relu(x)

        x = self.pool(x)

        x = torch.flatten(x, 1)

        return x