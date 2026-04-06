# Speech Emotion Recognition — ONNX Export & Quantization

Custom PyTorch model for speech emotion classification, optimized for fast inference via ONNX export and INT8 dynamic quantization.

## Results

| Format           | Latency  | Speedup | Size    |
|------------------|----------|---------|---------|
| PyTorch (FP32)   | 0.259ms  | 1x      | 1.11 MB |
| ONNX (FP32)      | 0.073ms  | 3.56x   | 1.11 MB |
| Quantized (INT8) | —        | —       | 0.30 MB |

- **78.8% accuracy** on test set
- **73% size reduction** via INT8 quantization

## Architecture

4-layer MLP with BatchNorm + Dropout:
Input → 512 → 256 → 128 → num_classes

## Training

- Adam, lr=0.001 | StepLR scheduler | 60 epochs | Batch 32
- 80/20 stratified split

## Setup

pip install torch onnx onnxruntime numpy scikit-learn

## Run

Execute notebook cells in order — training → export → benchmark
