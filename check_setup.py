# check_setup.py
import torch
from torchvision import datasets, transforms

# 1) Проверим устройство
use_mps = torch.backends.mps.is_available()
device = torch.device("mps" if use_mps else "cpu")
print("PyTorch:", torch.__version__)
print("MPS available:", use_mps)
print("Device:", device)

# 2) Пробуем скачать MNIST и взять один батч
transform = transforms.ToTensor()
ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)

from torch.utils.data import DataLoader
loader = DataLoader(ds, batch_size=32, shuffle=True)

images, labels = next(iter(loader))
print("Batch shape:", images.shape, "| Labels sample:", labels[:10].tolist())
