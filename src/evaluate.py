
import os
import time
import platform
import statistics
import torch

from src.preprocess import preprocess_image
from src.model import load_model, predict_image
from src.attention import extract_attention, attention_rollout


def synchronize(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def evaluate():

    os.makedirs("outputs", exist_ok=True)

    print("=" * 50)
    print("ViT PERFORMANCE EVALUATION")
    print("=" * 50)

    image, image_tensor = preprocess_image(
        "data/sample.jpg"
    )

    model, categories, device = load_model()

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    # Warm-up inference
    for _ in range(3):
        predict_image(
            model, image_tensor, categories, device
        )

    synchronize(device)

    # Measure inference latency
    inference_times = []

    for _ in range(10):

        synchronize(device)
        start = time.perf_counter()

        predictions = predict_image(
            model, image_tensor, categories, device
        )

        synchronize(device)

        inference_times.append(
            time.perf_counter() - start
        )

    average_time = statistics.mean(inference_times)

    # Attention extraction
    synchronize(device)
    start = time.perf_counter()

    attention_weights = extract_attention(
        model, image_tensor, device
    )

    synchronize(device)
    attention_time = time.perf_counter() - start

    # Attention rollout
    start = time.perf_counter()

    rollout = attention_rollout(attention_weights)

    synchronize(device)
    rollout_time = time.perf_counter() - start

    report = f"""
VISION TRANSFORMER PERFORMANCE REPORT
==============================================

MODEL SPECIFICATIONS

Model: ViT-B/16
Total parameters: {parameters:,}
Input resolution: 224 x 224
Patch size: 16 x 16
Image patches: 196
Total tokens: 197
Transformer layers: 12
Attention heads per layer: 12

HARDWARE AND SOFTWARE

Operating system: {platform.platform()}
Architecture: {platform.machine()}
Processing device: {device}
Python version: {platform.python_version()}
PyTorch version: {torch.__version__}

PERFORMANCE RESULTS

Inference runs: 10
Average inference time: {average_time * 1000:.2f} ms
Minimum inference time: {min(inference_times) * 1000:.2f} ms
Maximum inference time: {max(inference_times) * 1000:.2f} ms
Estimated sequential throughput: {1 / average_time:.2f} images/sec
Attention extraction time: {attention_time:.4f} seconds
Attention rollout time: {rollout_time:.4f} seconds

CLASSIFICATION RESULT

Predicted class: {predictions[0]['class']}
Confidence: {predictions[0]['confidence']:.2f}%

LIMITATIONS

Confidence is not classification accuracy.
Performance depends on hardware and software.
Benchmark uses a single sample image.
Attention maps are not definitive explanations.
Visualization rendering time is excluded.
==============================================
"""

    print(report)

    with open(
        "outputs/performance_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    print("PERFORMANCE EVALUATION COMPLETED")
    print("Saved: outputs/performance_report.txt")


if __name__ == "__main__":
    evaluate()
