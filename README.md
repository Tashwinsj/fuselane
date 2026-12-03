# FuseLane

CPU implicit-GEMM convolution, a fused bias-ReLU-residual epilogue, and optional CUDA, CUTLASS, NCCL, cuDNN, and TensorRT paths.

## Build and test

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
python3 python/validate.py
```

`python/validate.py` checks the CLI against a NumPy direct convolution and a SciPy FFT convolution at atol `1e-4`. Install `numpy` and `scipy` first. ResNet-50 3x3 maps in `shapes/resnet50_3x3.json` are checked against NumPy. `build/fuselane_bench` prints measured naive-versus-tiled times for those maps.

## GPU binaries

Configure with a CUDA toolkit on the machine. The CUDA targets are skipped when `nvcc` is absent.

- `fuselane_bench_cuda` reports tiled-versus-naive speedup on the ResNet-50 3x3 layers.
- `fuselane_wmma` is the FP16 WMMA kernel with the fused epilogue.
- `fuselane_cutlass` is built with `-DCUTLASS_DIR=/path/to/cutlass`. It is an SM80 FP16 Tensor Core GEMM whose epilogue is `relu(AB + bias) + residual`.
- `fuselane_cudnn` prints `our_ms / cudnn_ms` on the 56x56, 64-channel layer when cuDNN is installed.
- `fuselane_nccl` overlaps `ncclAllReduce` with the implicit-GEMM kernel on separate CUDA streams. The host schedule those streams follow is `tests/test_overlap`.

## TensorRT

```sh
python3 tensorrt/resnet_block.py resnet_block.onnx
python3 tensorrt/build_engine.py --onnx resnet_block.onnx --out-dir engines
python3 tensorrt/bench_p99.py --engine engines/block_fp16.plan --require-speedup 3
```

Each script exits 0 and prints `SKIP` when TensorRT, PyTorch, or a CUDA Python binding is not installed. `--require-speedup` is enforced only when the benchmark actually runs.
