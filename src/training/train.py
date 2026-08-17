import torch
import torch.nn as nn
from torch.optim import AdamW

from src.data.dataset import SyntheticChestXrayDataset
from src.data.dataloader import create_dataloader
from src.models.multimodal_model import MultimodalChestXrayModel


def main():

    print("======================================")
    print("MULTIMODAL TRAINING SMOKE TEST")
    print("======================================")

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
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

    print("Dataset size:", len(dataset))
    print("Number of batches:", len(dataloader))

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    print()
    print("Creating model...")

    model = MultimodalChestXrayModel(
        num_classes=7,
        pretrained_image=True,
    )

    model = model.to(device)

    # --------------------------------------------------
    # Freeze pretrained encoders
    # --------------------------------------------------

    for parameter in model.image_encoder.parameters():
        parameter.requires_grad = False

    for parameter in model.text_encoder.parameters():
        parameter.requires_grad = False

    # --------------------------------------------------
    # Loss
    # --------------------------------------------------

    criterion = nn.BCEWithLogitsLoss()

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------

    trainable_parameters = filter(
        lambda p: p.requires_grad,
        model.parameters()
    )

    optimizer = AdamW(
        trainable_parameters,
        lr=1e-3,
    )

    # --------------------------------------------------
    # Training
    # --------------------------------------------------

    model.train()

    epochs = 2

    for epoch in range(epochs):

        total_loss = 0.0

        print()
        print(
            f"========== Epoch {epoch + 1}/{epochs} =========="
        )

        for batch_index, batch in enumerate(
            dataloader
        ):

            images = batch["image"].to(
                device,
                non_blocking=True,
            )

            input_ids = batch["input_ids"].to(
                device,
                non_blocking=True,
            )

            attention_mask = batch[
                "attention_mask"
            ].to(
                device,
                non_blocking=True,
            )

            labels = batch["labels"].to(
                device,
                non_blocking=True,
            )

            # ------------------------------------------
            # Forward
            # ------------------------------------------

            logits = model(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            # ------------------------------------------
            # Loss
            # ------------------------------------------

            loss = criterion(
                logits,
                labels,
            )

            # ------------------------------------------
            # Backpropagation
            # ------------------------------------------

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            if batch_index % 10 == 0:

                print(
                    f"Batch {batch_index:02d} | "
                    f"Loss: {loss.item():.4f}"
                )

        average_loss = (
            total_loss / len(dataloader)
        )

        print(
            f"Epoch {epoch + 1} "
            f"Average Loss: {average_loss:.4f}"
        )

    # --------------------------------------------------
    # Save checkpoint
    # --------------------------------------------------

    checkpoint_path = (
        "checkpoints/"
        "synthetic_multimodal_model.pt"
    )

    torch.save(
        model.state_dict(),
        checkpoint_path,
    )

    print()
    print("Checkpoint saved:")
    print(checkpoint_path)

    print()
    print("======================================")
    print("TRAINING SMOKE TEST SUCCESSFUL!")
    print("======================================")


if __name__ == "__main__":
    main()