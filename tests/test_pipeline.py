import torch

from src.data.dataset import SyntheticChestXrayDataset
from src.data.dataloader import create_dataloader
from src.models.multimodal_model import (
    MultimodalChestXrayModel,
)


def main():

    print("======================================")
    print("END-TO-END PIPELINE TEST")
    print("======================================")

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------

    dataset = SyntheticChestXrayDataset(
        "data/synthetic/manifest.csv"
    )

    dataloader = create_dataloader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = MultimodalChestXrayModel(
        num_classes=7,
        pretrained_image=True,
    )

    model = model.to(device)

    model.eval()

    # --------------------------------------------------
    # Batch
    # --------------------------------------------------

    batch = next(iter(dataloader))

    images = batch["image"].to(device)

    input_ids = batch["input_ids"].to(device)

    attention_mask = batch[
        "attention_mask"
    ].to(device)

    labels = batch["labels"].to(device)

    print()
    print("Input:")
    print("Images:", images.shape)
    print("Input IDs:", input_ids.shape)
    print("Labels:", labels.shape)

    # --------------------------------------------------
    # Forward pass
    # --------------------------------------------------

    with torch.no_grad():

        logits = model(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    # --------------------------------------------------
    # Predictions
    # --------------------------------------------------

    probabilities = torch.sigmoid(
        logits
    )

    print()
    print("Output:")
    print("Logits:", logits.shape)

    print(
        "Probabilities:",
        probabilities.shape
    )

    print()
    print(
        "First sample probabilities:"
    )

    print(
        probabilities[0]
    )

    # --------------------------------------------------
    # Verify
    # --------------------------------------------------

    assert logits.shape == (
        4,
        7,
    )

    assert probabilities.shape == (
        4,
        7,
    )

    print()
    print("======================================")
    print("END-TO-END PIPELINE TEST SUCCESSFUL!")
    print("======================================")


if __name__ == "__main__":
    main()