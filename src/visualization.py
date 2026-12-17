
import os
import numpy as np
import matplotlib.pyplot as plt


def restore_image(image_tensor):

    image = image_tensor[0].detach().cpu().numpy()
    image = image.transpose(1, 2, 0)

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    return np.clip(image * std + mean, 0, 1)


def visualize_patches(image_tensor, patch_size=16):

    os.makedirs("outputs", exist_ok=True)

    image = restore_image(image_tensor)

    height, width, _ = image.shape

    rows = height // patch_size
    cols = width // patch_size

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.imshow(image)

    for x in range(0, width + 1, patch_size):
        ax.axvline(x - 0.5, color="yellow", linewidth=0.7)

    for y in range(0, height + 1, patch_size):
        ax.axhline(y - 0.5, color="yellow", linewidth=0.7)

    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)

    ax.set_title(
        f"ViT Image Patches ({rows * cols} patches)"
    )

    ax.axis("off")

    plt.savefig(
        "outputs/patch_grid.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    fig, axes = plt.subplots(
        rows, cols, figsize=(14, 14)
    )

    for row in range(rows):

        for col in range(cols):

            patch = image[
                row * patch_size:(row + 1) * patch_size,
                col * patch_size:(col + 1) * patch_size
            ]

            axes[row, col].imshow(patch)
            axes[row, col].axis("off")

    fig.suptitle("Individual Image Patches")

    plt.tight_layout()

    plt.savefig(
        "outputs/individual_patches.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Patch visualization completed.")
    print("Total patches:", rows * cols)


def visualize_attention_heads(
    image_tensor,
    attention_weights
):

    os.makedirs("outputs", exist_ok=True)

    image = restore_image(image_tensor)

    last_layer = attention_weights[-1][0]

    num_heads = last_layer.shape[0]

    fig, axes = plt.subplots(
        3, 4, figsize=(16, 12)
    )

    for head in range(num_heads):

        attention_map = last_layer[
            head, 0, 1:
        ].numpy()

        attention_map = attention_map.reshape(14, 14)

        attention_map = (
            attention_map - attention_map.min()
        ) / (
            attention_map.max()
            - attention_map.min()
            + 1e-8
        )

        ax = axes.flat[head]

        ax.imshow(image)

        ax.imshow(
            attention_map,
            cmap="jet",
            alpha=0.5,
            interpolation="bilinear",
            extent=(-0.5, 223.5, 223.5, -0.5)
        )

        ax.set_title(f"Attention Head {head + 1}")
        ax.axis("off")

    fig.suptitle(
        "ViT Final Layer - Multi-Head Attention",
        fontsize=18
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/attention_heads.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nMULTI-HEAD VISUALIZATION COMPLETED")
    print("Attention heads:", num_heads)
    print("Saved: outputs/attention_heads.png")


def visualize_rollout(image_tensor, rollout_mask):

    os.makedirs("outputs", exist_ok=True)

    image = restore_image(image_tensor)

    height, width = image.shape[:2]

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Attention rollout heatmap
    heatmap = axes[1].imshow(
        rollout_mask,
        cmap="jet",
        interpolation="bilinear",
        vmin=0,
        vmax=1
    )

    axes[1].set_title("Attention Rollout Heatmap")
    axes[1].axis("off")

    # Overlay attention on original image
    axes[2].imshow(image)

    axes[2].imshow(
        rollout_mask,
        cmap="jet",
        alpha=0.5,
        interpolation="bilinear",
        extent=(
            -0.5,
            width - 0.5,
            height - 0.5,
            -0.5
        ),
        vmin=0,
        vmax=1
    )

    axes[2].set_title("Attention Rollout Overlay")
    axes[2].axis("off")

    fig.suptitle(
        "Vision Transformer - Attention Rollout",
        fontsize=18
    )

    fig.colorbar(
        heatmap,
        ax=axes[1],
        fraction=0.046,
        pad=0.04
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/attention_rollout.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved: outputs/attention_rollout.png")


def visualize_layer_attention(image_tensor, attention_weights):

    os.makedirs("outputs", exist_ok=True)

    image = restore_image(image_tensor)

    height, width = image.shape[:2]

    num_layers = len(attention_weights)

    fig, axes = plt.subplots(
        3, 4, figsize=(18, 14)
    )

    axes = axes.flatten()

    for layer_idx, layer_attention in enumerate(attention_weights):

        # Average attention across all heads
        attention = (
            layer_attention[0]
            .detach()
            .cpu()
            .float()
            .mean(dim=0)
        )

        # Extract CLS token attention
        mask = attention[0, 1:]

        # Reshape into image patch grid
        mask = mask.reshape(14, 14).numpy()

        # Normalize attention values
        mask = (mask - mask.min()) / (
            mask.max() - mask.min() + 1e-8
        )

        axes[layer_idx].imshow(image)

        axes[layer_idx].imshow(
            mask,
            cmap="jet",
            alpha=0.5,
            interpolation="bilinear",
            extent=(
                -0.5,
                width - 0.5,
                height - 0.5,
                -0.5
            ),
            vmin=0,
            vmax=1
        )

        axes[layer_idx].set_title(
            f"Transformer Layer {layer_idx + 1}"
        )

        axes[layer_idx].axis("off")

    fig.suptitle(
        "ViT - Layer-wise Attention Visualization",
        fontsize=20
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/layer_attention.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nLAYER-WISE ATTENTION COMPLETED")
    print("Layers visualized:", num_layers)
    print("Saved: outputs/layer_attention.png")
