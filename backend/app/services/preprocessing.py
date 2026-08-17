import torch
from torchvision import transforms


# DenseNet preprocessing
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def preprocess_image(image):
    """
    Convert a PIL image into the tensor expected by DenseNet121.

    Output:
        Tensor of shape [1, 3, 224, 224]
    """

    tensor = image_transform(image)

    return tensor.unsqueeze(0)
