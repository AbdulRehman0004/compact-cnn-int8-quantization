# Compact CNN for CIFAR-10 with ONNX Runtime and INT8 quantization

A CIFAR-10 classifier designed to stay under 500 KB: a depthwise-separable CNN with 110,290 parameters, trained in PyTorch, exported to ONNX, benchmarked on CPU with ONNX Runtime and quantized to INT8 after training.

## Results

| Metric | FP32 (PyTorch) | FP32 (ONNX) | INT8 static | INT8 dynamic |
|---|---:|---:|---:|---:|
| Model size (KB) | 430.82 | 431.20 | **157.27** | 428.77 |
| Test accuracy (%) | 89.23 | 89.23 | 89.15 | 89.24 |
| Accuracy drop vs FP32 ONNX (%) | - | 0.00 | 0.08 | -0.01 |
| Inference time (ms/batch, CPU, batch=128) | 132.66 | 26.04 | **15.94** | 28.28 |

Measured on an Apple M2 CPU with Python 3.12.7. Training was CPU-only.

- Static INT8 quantization reduces the model from 431 KB to 157 KB with a 0.08-point accuracy drop.
- ONNX Runtime runs the FP32 model about five times faster per batch than the PyTorch baseline on the same CPU.
- Dynamic quantization keeps accuracy but barely changes the size, because the network is almost entirely convolutional.

## Method

1. **Architecture.** `CompactCIFARNet`: depthwise-separable Conv/BN/ReLU blocks, residual connections where shapes match, global average pooling and a small fully connected head.
2. **Training.** PyTorch, SGD with momentum, cosine learning-rate schedule and light regularization.
3. **Export.** FP32 model exported to ONNX and evaluated with ONNX Runtime on CPU.
4. **Static quantization.** `quantize_static` in ONNX Runtime with QDQ format, per-channel weights and MinMax calibration.
5. **Dynamic quantization.** Run as a comparison against the static result.

## Repository

| Path | Contents |
|---|---|
| [`compact_cnn_cifar10_int8.ipynb`](compact_cnn_cifar10_int8.ipynb) | The full pipeline: model, training, export, quantization and benchmarks |
| [`best_weights/`](best_weights) | Trained PyTorch checkpoint and the FP32, static INT8 and dynamic INT8 ONNX models |
| [`requirements.txt`](requirements.txt) | Python dependencies |

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook compact_cnn_cifar10_int8.ipynb
```

Run the cells in order to repeat training, export, quantization and the benchmarks. Timings depend on the CPU.

## License

[MIT](LICENSE)
