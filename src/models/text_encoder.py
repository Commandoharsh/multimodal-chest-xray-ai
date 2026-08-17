import torch
import torch.nn as nn
from transformers import AutoModel


class TextEncoder(nn.Module):
    """
    Transformer-based clinical text encoder.
    """

    def __init__(
        self,
        model_name="emilyalsentzer/Bio_ClinicalBERT",
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(model_name)

        self.output_dim = self.encoder.config.hidden_size

    def forward(self, input_ids, attention_mask):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # CLS token representation
        cls_embedding = outputs.last_hidden_state[:, 0, :]

        return cls_embedding