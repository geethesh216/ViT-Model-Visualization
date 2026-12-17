import sys
import torch
import torchvision
import numpy as np
import cv2
import matplotlib
from PIL import Image
from torchvision.models import vit_b_16, ViT_B_16_Weights

print("=" * 50)
print("ViT MODEL VISUALIZATION - SETUP TEST")
print("=" * 50)

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", np.__version__)
print("OpenCV:", cv2.__version__)
print("Matplotlib:", matplotlib.__version__)

print("\nApple MPS Available:", torch.backends.mps.is_available())

print("\nLoading pretrained Vision Transformer...")

weights = ViT_B_16_Weights.DEFAULT
model = vit_b_16(weights=weights)
model.eval()

print("Model: ViT-B/16")
print("Model loaded successfully!")

parameters = sum(p.numel() for p in model.parameters())
print("Total parameters:", f"{parameters:,}")

dummy_image = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    output = model(dummy_image)

print("Input shape:", dummy_image.shape)
print("Output shape:", output.shape)

assert output.shape == (1, 1000)

print("=" * 50)
print("ALL SETUP TESTS PASSED SUCCESSFULLY")
print("=" * 50)