import torch.nn as nn


class ClassificationHead(nn.Module):

    def __init__(
        self,
        input_dim=512,
        num_classes=7,
        dropout=0.2,
    ):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):

        return self.classifier(x)