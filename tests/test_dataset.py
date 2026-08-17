from src.data.dataset import SyntheticChestXrayDataset
from src.data.dataloader import create_dataloader


def main():

    print("======================================")
    print("DATASET TEST")
    print("======================================")

    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------

    dataset = SyntheticChestXrayDataset(
        "data/synthetic/manifest.csv"
    )

    print("Dataset size:", len(dataset))

    # --------------------------------------------------
    # Test one sample
    # --------------------------------------------------

    sample = dataset[0]

    print()
    print("Single sample:")
    print("Image:", sample["image"].shape)
    print("Input IDs:", sample["input_ids"].shape)
    print("Attention mask:", sample["attention_mask"].shape)
    print("Labels:", sample["labels"].shape)
    print("Label values:", sample["labels"])

    # --------------------------------------------------
    # DataLoader
    # --------------------------------------------------

    dataloader = create_dataloader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )

    batch = next(iter(dataloader))

    print()
    print("Batch:")
    print("Images:", batch["image"].shape)
    print("Input IDs:", batch["input_ids"].shape)
    print("Attention mask:", batch["attention_mask"].shape)
    print("Labels:", batch["labels"].shape)

    print()
    print("======================================")
    print("DATASET TEST SUCCESSFUL!")
    print("======================================")


if __name__ == "__main__":
    main()