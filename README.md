# FuseLane

Direct convolution and a tiled implicit GEMM for the same NCHW layer. The GEMM is output channels by `N*P*Q`, reduced over `C*R*S`. Tiles are 8 by 8 by 16. The input window is indexed from the output pixel, so the im2col matrix is never materialized. The reduction walks `(c, r, s)`, the same order as the naive kernel, which is why the FP32 results match rather than merely coming close. `relu(conv + bias) + residual` is applied at the store.

```mermaid
flowchart LR
  input[NCHW activation] --> gemm[Tiled implicit GEMM]
  filter[Filter] --> gemm
  gemm --> epi["relu(acc + bias) + residual"]
  epi --> out[NCHW output]
```

`ctest` checks the naive kernel, the tiled kernel, and the fused epilogue against each other, including the residual add and the ReLU cutoff. `python/validate.py` checks the CLI against a NumPy direct convolution and a SciPy FFT convolution at absolute tolerance `1e-4`. The four ResNet-50 3x3 shapes in `shapes/resnet50_3x3.json` (56x56/64, 28x28/128, 14x14/256, 7x7/512) are checked against NumPy. `build/fuselane_bench` prints measured naive and tiled times for those shapes.

The host overlap schedule walks the backward pass from the last layer to the first. Compute of layer `i` runs on one stream. The all-reduce of that layer starts at `max(compute end, comm cursor)`, so it sits inside the backward of layer `i-1`. `tests/test_overlap.cpp` asserts that containment. Layer 0's all-reduce stays after its compute.

## GPU builds

CMake turns on CUDA when `nvcc` is on the path. Without it, the CPU library and the tests above are the whole build.

- `fuselane_bench_cuda` times the tiled kernel against the naive kernel on the same ResNet-50 3x3 layers and prints the speedup it measured.
- `fuselane_wmma` is an FP16 WMMA kernel with the fused epilogue. `fuselane_cutlass` is built with `-DCUTLASS_DIR` and is an SM80 FP16 Tensor Core GEMM whose epilogue is `relu(AB + bias) + residual`.
- `fuselane_cudnn` prints `our_ms / cudnn_ms` for the 56x56, 64-channel layer when cuDNN is installed.
- `fuselane_nccl` runs `ncclAllReduce` on the communication stream using the schedule above.

```sh
python3 tensorrt/resnet_block.py resnet_block.onnx
python3 tensorrt/build_engine.py --onnx resnet_block.onnx --out-dir engines
python3 tensorrt/bench_p99.py --engine engines/block_fp16.plan --require-speedup 3
```

Those scripts export a conv-bias-ReLU-residual block, build FP16 and INT8 engines, and compare batch-1 p99 with a PyTorch eager loop. Each one exits 0 and prints `SKIP` when TensorRT or CUDA is missing. `--require-speedup` is enforced only when the benchmark runs.

## Build

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
python3 python/validate.py
```

`python/validate.py` needs NumPy and SciPy (`python/requirements.txt`).

## Layout

- `src/conv_implicit_gemm.cpp` — tiled GEMM and the fused store
- `src/conv_naive.cpp` — the reference loop nest
- `src/epilogue.cpp` — `relu(acc + bias) + residual`
- `src/overlap_schedule.cpp` — host model of the backward overlap
- `python/validate.py` — NumPy and SciPy checks
- `cuda/` — the same kernels, compiled only with `nvcc`
