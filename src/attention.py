import torch


def extract_attention(model, image_tensor, device):

    attention_weights = []
    original_forwards = []

    model.eval()

    def create_attention_forward(original_forward):

        def attention_forward(*args, **kwargs):

            kwargs["need_weights"] = True
            kwargs["average_attn_weights"] = False

            output, weights = original_forward(
                *args, **kwargs
            )

            attention_weights.append(
                weights.detach().cpu()
            )

            return output, weights

        return attention_forward

    try:

        for layer in model.encoder.layers:

            attention = layer.self_attention

            original_forward = attention.forward

            original_forwards.append(
                (attention, original_forward)
            )

            attention.forward = create_attention_forward(
                original_forward
            )

        with torch.no_grad():

            model(image_tensor.to(device))

    finally:

        for attention, original_forward in original_forwards:

            attention.forward = original_forward

    if not attention_weights:

        raise RuntimeError(
            "No attention weights were extracted."
        )

    print("\nATTENTION EXTRACTION COMPLETED")
    print("Transformer layers:", len(attention_weights))

    for i, weights in enumerate(attention_weights):

        print(
            f"Layer {i + 1}: "
            f"{tuple(weights.shape)}"
        )

    return attention_weights


def attention_rollout(attention_weights):

    num_tokens = attention_weights[0].shape[-1]

    result = torch.eye(num_tokens)

    for layer_attention in attention_weights:

        # Average attention across all heads
        attention = layer_attention[0].float().mean(dim=0)

        # Include residual connections
        identity = torch.eye(num_tokens)

        attention = attention + identity

        # Normalize each row
        attention = attention / attention.sum(
            dim=-1, keepdim=True
        )

        # Combine attention across layers
        result = attention @ result

    # Extract CLS token attention to image patches
    mask = result[0, 1:]

    mask = mask.reshape(14, 14)

    # Normalize for visualization
    mask = (
        mask - mask.min()
    ) / (
        mask.max() - mask.min() + 1e-8
    )

    print("\nATTENTION ROLLOUT COMPLETED")
    print("Layers combined:", len(attention_weights))
    print("Rollout shape:", tuple(mask.shape))

    return mask.numpy()
