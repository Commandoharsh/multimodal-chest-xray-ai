import torch


def test_cuda():
    assert torch.cuda.is_available(), "CUDA is not available"

    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA:", torch.version.cuda)


if __name__ == "__main__":
    test_cuda()