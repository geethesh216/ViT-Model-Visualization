from src.validation import validate_results
from src.preprocess import preprocess_image
from src.model import load_model, predict_image

from src.attention import (
    extract_attention,
    attention_rollout,
)

from src.visualization import (
    visualize_patches,
    visualize_attention_heads,
    visualize_rollout,
    visualize_layer_attention
)


def main():

    print("=" * 50)
    print("VISION TRANSFORMER MODEL VISUALIZATION")
    print("=" * 50)

    image_path = "data/sample.jpg"

    image, image_tensor = preprocess_image(image_path)

    print("Input shape:", image_tensor.shape)

    model, categories, device = load_model()

    print("Processing device:", device)

    predictions = predict_image(
        model,
        image_tensor,
        categories,
        device
    )

    print("\nTOP 5 PREDICTIONS")

    for i, prediction in enumerate(predictions, 1):

        print(
            f"{i}. {prediction['class']} - "
            f"{prediction['confidence']:.2f}%"
        )

    # Patch visualization
    visualize_patches(
        image_tensor,
        patch_size=16
    )

    # Extract attention weights
    attention_weights = extract_attention(
        model,
        image_tensor,
        device
    )

    # Visualize individual attention heads
    visualize_attention_heads(
        image_tensor,
        attention_weights
    )

    # Calculate attention rollout
    rollout_mask = attention_rollout(
        attention_weights
    )

    # Visualize attention rollout
    visualize_rollout(
        image_tensor,
        rollout_mask
    )
    # Layer-wise attention visualization
    visualize_layer_attention(
        image_tensor,
        attention_weights
    )
        # Validate model results
    validate_results(
        image_tensor,
        attention_weights,
        rollout_mask
    )
    print("\nAll operations completed successfully!")


if __name__ == "__main__":
    main()
