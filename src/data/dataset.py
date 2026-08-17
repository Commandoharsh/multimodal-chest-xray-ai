from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import AutoTokenizer


LABELS = [
    "atelectasis",
    "cardiomegaly",
    "consolidation",
    "edema",
    "pleural_effusion",
    "pneumonia",
    "pneumothorax",
]


class SyntheticChestXrayDataset(Dataset):

    def __init__(
        self,
        manifest_path,
        tokenizer_name="emilyalsentzer/Bio_ClinicalBERT",
        max_length=256,
    ):
        self.manifest_path = Path(manifest_path)

        # Project root:
        # multimodal-chest-xray-ai/
        self.project_root = self.manifest_path.parents[2]

        self.dataframe = pd.read_csv(
            self.manifest_path
        )

        print("Loading tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name
        )

        self.max_length = max_length

        self.image_transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[
                        0.485,
                        0.456,
                        0.406,
                    ],
                    std=[
                        0.229,
                        0.224,
                        0.225,
                    ],
                ),
            ]
        )

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        # --------------------------------------------------
        # IMAGE
        # --------------------------------------------------

        image_path = (
            self.project_root
            / row["image_path"]
        )

        image = Image.open(
            image_path
        ).convert("L")

        image = self.image_transform(image)

        # --------------------------------------------------
        # RADIOLOGY REPORT
        # --------------------------------------------------

        report = str(row["report"])

        encoded = self.tokenizer(
            report,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        input_ids = encoded[
            "input_ids"
        ].squeeze(0)

        attention_mask = encoded[
            "attention_mask"
        ].squeeze(0)

        # --------------------------------------------------
        # DISEASE LABELS
        # --------------------------------------------------

        labels = torch.tensor(
            [
                float(row[label])
                for label in LABELS
            ],
            dtype=torch.float32,
        )

        return {
            "image": image,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }