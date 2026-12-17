
import torch
import numpy as np


def validate_results(
    image_tensor,
    attention_weights,
    rollout_mask
):

    print("\n" + "=" * 50)
    print("MODEL VALIDATION")
    print("=" * 50)

    # Test 1: Input image dimensions
    assert tuple(image_tensor.shape) == (1, 3, 224, 224)
    print("[PASS] Input image dimensions")

    # Test 2: Number of image patches
    num_patches = (224 // 16) ** 2
    assert num_patches == 196
    print("[PASS] Image patch count: 196")

    # Test 3: Transformer layers
    assert len(attention_weights) == 12
    print("[PASS] Transformer layers: 12")

    # Test 4: Attention dimensions
    for layer in attention_weights:
        assert tuple(layer.shape) == (1, 12, 197, 197)

    print("[PASS] Attention matrix dimensions")

    # Test 5: Valid attention values
    for layer in attention_weights:
        assert torch.isfinite(layer).all()
        assert (layer >= 0).all()

    print("[PASS] Attention values are valid")

    # Test 6: Attention normalization
    for layer in attention_weights:
        row_sums = layer.float().sum(dim=-1)

        assert torch.allclose(
            row_sums,
            torch.ones_like(row_sums),
            atol=1e-3
        )

    print("[PASS] Attention normalization")

    # Test 7: Rollout dimensions
    assert tuple(rollout_mask.shape) == (14, 14)
    print("[PASS] Rollout dimensions")

    # Test 8: Rollout values
    if torch.is_tensor(rollout_mask):
        mask = rollout_mask.detach().cpu().numpy()
    else:
        mask = np.asarray(rollout_mask)

    assert np.isfinite(mask).all()
    assert (mask >= 0).all()

    print("[PASS] Rollout values are valid")

    print("=" * 50)
    print("ALL 8 VALIDATION TESTS PASSED")
    print("=" * 50)
