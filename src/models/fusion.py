import torch
import torch.nn as nn


class MultimodalFusion(nn.Module):

    def __init__(
        self,
        image_dim=1024,
        text_dim=768,
        fusion_dim=512,
        dropout=0.2,
    ):
        super().__init__()

        self.image_projection = nn.Sequential(
            nn.Linear(image_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.text_projection = nn.Sequential(
            nn.Linear(text_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, image_embedding, text_embedding):

        image_features = self.image_projection(
            image_embedding
        )

        text_features = self.text_projection(
            text_embedding
        )

        combined = torch.cat(
            [image_features, text_features],
            dim=1,
        )

        fused = self.fusion(combined)

        return fused