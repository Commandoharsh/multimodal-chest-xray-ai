from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


# ============================================================
# CONFIG
# ============================================================

SEED = 42
NUM_SAMPLES = 300
IMAGE_SIZE = 224

random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = PROJECT_ROOT / "data" / "synthetic" / "images"
CSV_PATH = PROJECT_ROOT / "data" / "synthetic" / "manifest.csv"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)


LABELS = [
    "atelectasis",
    "cardiomegaly",
    "consolidation",
    "edema",
    "pleural_effusion",
    "pneumonia",
    "pneumothorax",
]


# ============================================================
# REPORT TEMPLATES
# ============================================================

REPORTS = {
    "atelectasis":
        "There is mild linear atelectatic opacity in the lower lung.",
    "cardiomegaly":
        "The cardiac silhouette is mildly enlarged.",
    "consolidation":
        "There is focal airspace consolidation.",
    "edema":
        "There is mild bilateral pulmonary edema.",
    "pleural_effusion":
        "There is a small pleural effusion.",
    "pneumonia":
        "There is focal opacity suspicious for pneumonia.",
    "pneumothorax":
        "There is a small pneumothorax.",
}


# ============================================================
# SYNTHETIC IMAGE GENERATOR
# ============================================================

def generate_image(labels):
    """
    Generate a simple X-ray-like grayscale image.

    This is synthetic data purely for testing the ML pipeline.
    """

    # Dark background with Gaussian-like noise
    image = np.random.normal(
        loc=35,
        scale=12,
        size=(IMAGE_SIZE, IMAGE_SIZE),
    )

    image = np.clip(image, 0, 255).astype(np.uint8)

    pil_image = Image.fromarray(image, mode="L")

    draw = ImageDraw.Draw(pil_image)

    center = IMAGE_SIZE // 2

    # --------------------------------------------------------
    # Lung fields
    # --------------------------------------------------------

    draw.ellipse(
        (25, 30, center - 5, 205),
        fill=65,
    )

    draw.ellipse(
        (center + 5, 30, 199, 205),
        fill=65,
    )

    # --------------------------------------------------------
    # Cardiomegaly
    # --------------------------------------------------------

    if labels["cardiomegaly"]:

        draw.ellipse(
            (75, 100, 150, 190),
            fill=110,
        )

    else:

        draw.ellipse(
            (90, 115, 135, 175),
            fill=85,
        )

    # --------------------------------------------------------
    # Consolidation / pneumonia
    # --------------------------------------------------------

    if labels["consolidation"] or labels["pneumonia"]:

        draw.ellipse(
            (35, 90, 95, 150),
            fill=120,
        )

    # --------------------------------------------------------
    # Pleural effusion
    # --------------------------------------------------------

    if labels["pleural_effusion"]:

        draw.rectangle(
            (25, 175, 95, 200),
            fill=115,
        )

    # --------------------------------------------------------
    # Pneumothorax
    # --------------------------------------------------------

    if labels["pneumothorax"]:

        draw.line(
            (30, 40, 30, 180),
            fill=180,
            width=3,
        )

    # --------------------------------------------------------
    # Edema
    # --------------------------------------------------------

    if labels["edema"]:

        for x in range(45, 180, 15):

            draw.line(
                (x, 80, x + 10, 170),
                fill=100,
                width=2,
            )

    # --------------------------------------------------------
    # Atelectasis
    # --------------------------------------------------------

    if labels["atelectasis"]:

        draw.line(
            (45, 160, 90, 175),
            fill=150,
            width=4,
        )

    return pil_image


# ============================================================
# REPORT GENERATOR
# ============================================================

def generate_report(labels):
    findings = []

    for label in LABELS:

        if labels[label]:

            findings.append(
                REPORTS[label]
            )

    if not findings:

        return (
            "The lungs are clear. "
            "No focal airspace disease. "
            "No pleural effusion or pneumothorax. "
            "Heart size is within normal limits."
        )

    return " ".join(findings)


# ============================================================
# DATASET GENERATION
# ============================================================

def main():

    rows = []

    for index in range(NUM_SAMPLES):

        # Random multi-label disease assignment
        labels = {
            label: int(
                random.random() < 0.25
            )
            for label in LABELS
        }

        image = generate_image(labels)

        filename = f"synthetic_{index:05d}.png"

        image_path = IMAGE_DIR / filename

        image.save(image_path)

        report = generate_report(labels)

        row = {
            "sample_id": index,
            "image_path": str(
                image_path.relative_to(PROJECT_ROOT)
            ),
            "report": report,
        }

        for label in LABELS:

            row[label] = labels[label]

        rows.append(row)

    dataframe = pd.DataFrame(rows)

    dataframe.to_csv(
        CSV_PATH,
        index=False,
    )

    print("Synthetic dataset created.")
    print(f"Samples: {len(dataframe)}")
    print(f"Manifest: {CSV_PATH}")
    print(f"Images: {IMAGE_DIR}")


if __name__ == "__main__":
    main()