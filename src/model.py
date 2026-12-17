import torch
from torchvision.models import vit_b_16, ViT_B_16_Weights


def load_model():
    weights = ViT_B_16_Weights.DEFAULT

    model = vit_b_16(weights=weights)
    model.eval()

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    model = model.to(device)

    categories = weights.meta["categories"]

    return model, categories, device


def predict_image(model, image_tensor, categories, device):
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)

    scores, indices = torch.topk(probabilities, 5)

    predictions = []

    for score, index in zip(scores[0], indices[0]):
        predictions.append({
            "class": categories[index.item()],
            "confidence": score.item() * 100
        })

    return predictions