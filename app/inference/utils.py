import torch

def get_device_info():
    print("Torch:", torch.__version__)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if device == "cuda":
        print("CUDA:", torch.version.cuda)
        print("GPU:", torch.cuda.get_device_name(0))
        print("SM:", torch.cuda.get_device_capability())