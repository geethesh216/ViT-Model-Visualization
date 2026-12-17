
# Vision Transformer (ViT) Model Visualization

## Author
Geethesh Gowtham Podugu

## Project Overview

This project demonstrates the internal working of a
pretrained Vision Transformer (ViT-B/16) through image
classification, patch visualization, multi-head attention
visualization, layer-wise attention analysis and attention
rollout.

The main objective is to make the decision-making process
of Vision Transformers more interpretable by visualizing
attention patterns across different transformer layers.

## Objectives

- Understand the architecture of Vision Transformers.
- Visualize image patch formation.
- Perform image classification using pretrained ViT.
- Extract and visualize multi-head self-attention.
- Analyze attention across transformer layers.
- Implement attention rollout.
- Validate attention matrices and model outputs.
- Evaluate computational performance.

## Technologies Used

- Python 3.10.13
- PyTorch
- Torchvision
- NumPy
- OpenCV
- Matplotlib
- Pillow
- Apple Metal Performance Shaders (MPS)
- Visual Studio Code

## Model Architecture

| Specification | Value |
|---|---|
| Model | ViT-B/16 |
| Pretraining Dataset | ImageNet-1K |
| Input Resolution | 224 x 224 |
| Patch Size | 16 x 16 |
| Number of Patches | 196 |
| Total Tokens | 197 |
| Transformer Layers | 12 |
| Attention Heads per Layer | 12 |
| Embedding Dimension | 768 |
| Total Parameters | 86,567,656 |
| Output Classes | 1000 |

## Methodology

1. Load the input image.
2. Resize and normalize the image.
3. Load the pretrained Vision Transformer.
4. Generate image classification predictions.
5. Visualize the 196 image patches.
6. Extract attention matrices from all 12 layers.
7. Visualize individual attention heads.
8. Compute attention rollout.
9. Generate layer-wise attention visualizations.
10. Validate the generated results.
11. Measure computational performance.

## Project Structure

    ViT-Model-Visualization/
    ├── data/
    │   └── sample.jpg
    ├── outputs/
    │   ├── patch_grid.png
    │   ├── individual_patches.png
    │   ├── attention_heads.png
    │   ├── attention_rollout.png
    │   ├── layer_attention.png
    │   └── performance_report.txt
    ├── src/
    │   ├── __init__.py
    │   ├── preprocess.py
    │   ├── model.py
    │   ├── attention.py
    │   ├── visualization.py
    │   ├── validation.py
    │   └── evaluate.py
    ├── tests/
    ├── main.py
    ├── test_setup.py
    ├── requirements.txt
    └── README.md

## Installation

Create a virtual environment:

    python3 -m venv venv

Activate the environment on macOS or Linux:

    source venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

The pretrained model weights are downloaded automatically
during the first execution.

## Execution

Run the setup test:

    python test_setup.py

Run the complete visualization pipeline:

    python main.py

Run performance evaluation:

    python -m src.evaluate

## Image Classification Results

The sample image contains a Samoyed dog.

| Rank | Predicted Class | Confidence |
|---|---|---|
| 1 | Samoyed | 79.97% |
| 2 | Pomeranian | 3.70% |
| 3 | Keeshond | 1.72% |
| 4 | Japanese Spaniel | 0.57% |
| 5 | Eskimo Dog | 0.51% |

## Image Patch Visualization

The input image is divided into 196 non-overlapping
patches, each measuring 16 x 16 pixels.

![Patch Grid](outputs/patch_grid.png)

![Individual Patches](outputs/individual_patches.png)

## Multi-Head Self-Attention

Self-attention allows the model to capture relationships
between different image tokens.

The final transformer layer contains 12 attention heads.
Each head can exhibit different spatial attention patterns.

![Attention Heads](outputs/attention_heads.png)

## Attention Rollout

Attention rollout combines attention information across
transformer layers to estimate how attention propagates
through the network.

The resulting spatial attention map has dimensions 14 x 14
and is resized for visualization over the input image.

![Attention Rollout](outputs/attention_rollout.png)

## Layer-Wise Attention Visualization

Attention maps from all 12 transformer layers are
visualized to study how attention patterns evolve
throughout the network.

![Layer Attention](outputs/layer_attention.png)

## Validation and Testing

All eight validation checks passed successfully.

| Validation Test | Status |
|---|---|
| Input Image Dimensions | PASS |
| Image Patch Count | PASS |
| Transformer Layer Count | PASS |
| Attention Matrix Dimensions | PASS |
| Attention Value Validity | PASS |
| Attention Normalization | PASS |
| Rollout Dimensions | PASS |
| Rollout Value Validity | PASS |

## Hardware Specifications

- Device: MacBook Air
- Processor: Apple M2
- RAM: 8 GB
- Architecture: ARM64
- Operating System: macOS
- Processing Backend: Apple MPS

## Performance Evaluation

The benchmark was conducted using three warm-up runs
followed by ten measured inference runs.

| Metric | Result |
|---|---|
| Average Inference Time | 29.72 ms |
| Minimum Inference Time | 29.46 ms |
| Maximum Inference Time | 29.92 ms |
| Estimated Throughput | 33.65 images/sec |
| Attention Extraction Time | 47.10 ms |
| Attention Rollout Time | 13.30 ms |
| Validation Tests Passed | 8/8 |

Detailed performance report:

[Performance Report](outputs/performance_report.txt)

## Observations

- The pretrained model predicted Samoyed as the most
  probable class for the sample image.
- Different attention heads exhibited different spatial
  attention patterns.
- Some attention heads focused on facial regions,
  while others attended to background regions.
- Attention rollout combined information across all
  twelve transformer layers.
- Apple MPS enabled hardware-accelerated inference.

## Limitations

- Evaluation was performed using a single sample image.
- Prediction confidence does not represent model accuracy.
- Attention maps do not provide definitive causal
  explanations of model predictions.
- Performance depends on hardware and software.
- Visualization rendering time is excluded from the
  inference benchmark.
- The model is limited to its pretrained class categories.

## Future Improvements

- Support multiple input images.
- Develop an interactive visualization dashboard.
- Compare different Vision Transformer architectures.
- Evaluate performance using larger datasets.
- Explore gradient-based explainability techniques.
- Compare CPU, GPU and MPS performance.

## References

- Vision Transformer Research Paper:
  https://arxiv.org/abs/2010.11929

- PyTorch:
  https://pytorch.org/

- Torchvision:
  https://docs.pytorch.org/vision/

- Sample Image:
  https://github.com/pytorch/hub/blob/master/images/dog.jpg

## Conclusion

This project demonstrates the internal attention
mechanisms of a pretrained Vision Transformer using
image classification and multiple visualization methods.

The implementation provides a practical approach to
understanding image patches, self-attention, attention
propagation and computational performance.

## Author

Geethesh Gowtham Podugu

GitHub: https://github.com/geethesh216
