from PIL import Image
from torchvision.models import ViT_B_16_Weights


def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")

    weights = ViT_B_16_Weights.DEFAULT
    transform = weights.transforms()

    image_tensor = transform(image).unsqueeze(0)

    return image, image_tensor