import torch
from transformers import AutoTokenizer

from src.models.multimodal_model import MultimodalChestXrayModel


MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"


def main():

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))


    # --------------------------------------------------
    # Tokenizer
    # --------------------------------------------------

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )


    # --------------------------------------------------
    # Example radiology report
    # --------------------------------------------------

    reports = [
        "The lungs are clear. No focal consolidation, pleural effusion, or pneumothorax."
        " The heart size is within normal limits."
    ]


    encoded = tokenizer(
        reports,
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )


    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)


    print("Input IDs shape:", input_ids.shape)
    print("Vocabulary size:", tokenizer.vocab_size)


    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    print("Loading multimodal model...")

    model = MultimodalChestXrayModel(
        text_model_name=MODEL_NAME,
        num_classes=7,
        pretrained_image=True,
    )

    model = model.to(device)

    model.eval()


    # --------------------------------------------------
    # Fake X-ray images
    # --------------------------------------------------

    batch_size = len(reports)

    images = torch.randn(
        batch_size,
        3,
        224,
        224,
        device=device,
    )


    # --------------------------------------------------
    # Forward pass
    # --------------------------------------------------

    print("Running forward pass...")

    with torch.no_grad():

        logits = model(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )


    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    print()
    print("========================================")
    print("MODEL TEST RESULTS")
    print("========================================")

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("Image shape:", images.shape)
    print("Input IDs shape:", input_ids.shape)
    print("Output shape:", logits.shape)

    print("Logits:")
    print(logits)

    print()
    print("Model test successful!")
    print("========================================")


if __name__ == "__main__":
    main()