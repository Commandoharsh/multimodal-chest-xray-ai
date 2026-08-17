import os

import torch
from PIL import Image
from transformers import AutoTokenizer

from src.models.multimodal_model import MultimodalChestXrayModel

from backend.app.services.preprocessing import preprocess_image


MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"

CHECKPOINT_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "checkpoints",
        "synthetic_multimodal_model.pt",
    )
)


CLASS_NAMES = [
    "atelectasis",
    "cardiomegaly",
    "consolidation",
    "edema",
    "pleural_effusion",
    "pneumonia",
    "pneumothorax",
]


class MultimodalInference:

    def __init__(self):

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print("Loading multimodal model...")
        print("Device:", self.device)

        if torch.cuda.is_available():
            print(
                "GPU:",
                torch.cuda.get_device_name(0),
            )

        # ----------------------------------------------
        # Tokenizer
        # ----------------------------------------------

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )

        # ----------------------------------------------
        # Model
        # ----------------------------------------------

        self.model = MultimodalChestXrayModel(
            text_model_name=MODEL_NAME,
            num_classes=7,
            pretrained_image=True,
        )

        # ----------------------------------------------
        # Load checkpoint
        # ----------------------------------------------

        if not os.path.exists(CHECKPOINT_PATH):
            raise FileNotFoundError(
                f"Checkpoint not found: {CHECKPOINT_PATH}"
            )

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=self.device,
        )

        self.model.load_state_dict(
            checkpoint
        )

        self.model = self.model.to(
            self.device
        )

        self.model.eval()

        print("Model loaded successfully.")

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        report: str,
    ):

        # ----------------------------------------------
        # Image
        # ----------------------------------------------

        image_tensor = preprocess_image(
            image
        )

        image_tensor = image_tensor.to(
            self.device
        )

        # ----------------------------------------------
        # Text
        # ----------------------------------------------

        encoded = self.tokenizer(
            report,
            padding="max_length",
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )

        input_ids = encoded[
            "input_ids"
        ].to(self.device)

        attention_mask = encoded[
            "attention_mask"
        ].to(self.device)

        # ----------------------------------------------
        # Model
        # ----------------------------------------------

        logits = self.model(
            images=image_tensor,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # ----------------------------------------------
        # Multi-label probabilities
        # ----------------------------------------------

        probabilities = torch.sigmoid(
            logits
        )

        probabilities = probabilities[
            0
        ].detach().cpu().tolist()

        predictions = {
            class_name: float(probability)
            for class_name, probability
            in zip(
                CLASS_NAMES,
                probabilities,
            )
        }

        return predictions


# ------------------------------------------------------
# Global inference engine
# ------------------------------------------------------

inference_engine = MultimodalInference()
