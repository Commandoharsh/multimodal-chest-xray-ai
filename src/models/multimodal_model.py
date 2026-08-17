import torch.nn as nn

from .image_encoder import ImageEncoder
from .text_encoder import TextEncoder
from .fusion import MultimodalFusion
from .classifier import ClassificationHead


class MultimodalChestXrayModel(nn.Module):

    def __init__(
        self,
        text_model_name="emilyalsentzer/Bio_ClinicalBERT",
        num_classes=7,
        pretrained_image=True,
    ):
        super().__init__()

        # Image encoder
        self.image_encoder = ImageEncoder(
            pretrained=pretrained_image
        )

        # Text encoder
        self.text_encoder = TextEncoder(
            model_name=text_model_name
        )

        # Fusion
        self.fusion = MultimodalFusion(
            image_dim=self.image_encoder.output_dim,
            text_dim=self.text_encoder.output_dim,
            fusion_dim=512,
        )

        # Classification
        self.classifier = ClassificationHead(
            input_dim=512,
            num_classes=num_classes,
        )

    def forward(
        self,
        images,
        input_ids,
        attention_mask,
    ):

        image_embedding = self.image_encoder(images)

        text_embedding = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        fused_embedding = self.fusion(
            image_embedding,
            text_embedding,
        )

        logits = self.classifier(
            fused_embedding
        )

        return logits