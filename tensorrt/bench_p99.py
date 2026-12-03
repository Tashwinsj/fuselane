"""Batch-1 p99 latency of a TensorRT engine versus PyTorch eager.

Exits 0 with a SKIP line when TensorRT, PyTorch, or a CUDA binding is missing.
--require-speedup 3 fails when the engine ran and eager_p99 / engine_p99 is
below the requested ratio.
"""

import argparse
import sys
from pathlib import Path


def skip(message):
    print(f"SKIP: {message}")
    return 0


def percentile(values, pct):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def pytorch_p99(channels, spatial, iters):
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from resnet_block import build_module

    model = build_module(channels).cuda()
    sample = torch.randn(1, channels, spatial, spatial, device="cuda")
    for _ in range(10):
        model(sample)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        start.record()
        model(sample)
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return percentile(samples, 99)


def tensorrt_p99(engine_path, iters):
    import numpy as np
    import tensorrt as trt

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
    context = engine.create_execution_context()
    input_name = engine.get_tensor_name(0)
    output_name = engine.get_tensor_name(1)
    input_shape = tuple(context.get_tensor_shape(input_name))
    output_shape = tuple(context.get_tensor_shape(output_name))
    host_in = np.random.randn(*input_shape).astype(np.float32)
    host_out = np.empty(output_shape, dtype=np.float32)
    try:
        from cuda.bindings import runtime as cudart

        def alloc(nbytes):
            err, ptr = cudart.cudaMalloc(nbytes)
            if err != cudart.cudaError_t.cudaSuccess:
                raise RuntimeError(str(err))
            return ptr

        def copy_in(ptr):
            cudart.cudaMemcpy(ptr, host_in.ctypes.data, host_in.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)

        def sync():
            cudart.cudaDeviceSynchronize()

        d_in = alloc(host_in.nbytes)
        d_out = alloc(host_out.nbytes)
    except ImportError:
        import pycuda.autoinit  # noqa: F401
        import pycuda.driver as cuda

        d_in = cuda.mem_alloc(host_in.nbytes)
        d_out = cuda.mem_alloc(host_out.nbytes)

        def copy_in(ptr):
            cuda.memcpy_htod(ptr, host_in)

        def sync():
            cuda.Context.synchronize()

    context.set_tensor_address(input_name, int(d_in))
    context.set_tensor_address(output_name, int(d_out))
    copy_in(d_in)
    for _ in range(10):
        context.execute_async_v3(0)
    sync()
    import time

    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        context.execute_async_v3(0)
        sync()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return percentile(samples, 99)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--spatial", type=int, default=56)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--require-speedup", type=float, default=0.0)
    args = parser.parse_args()
    try:
        import torch  # noqa: F401
        import tensorrt  # noqa: F401
    except ImportError:
        return skip("TensorRT or PyTorch is not installed")
    if not args.engine.is_file():
        return skip(f"{args.engine} does not exist")
    if not torch.cuda.is_available():
        return skip("CUDA is not available to PyTorch")
    eager = pytorch_p99(args.channels, args.spatial, args.iters)
    engine = tensorrt_p99(args.engine, args.iters)
    speedup = eager / engine if engine else 0.0
    print(f"batch1_p99_ms eager={eager:.4f} tensorrt={engine:.4f} speedup={speedup:.3f}")
    if args.require_speedup and speedup < args.require_speedup:
        print(f"speedup {speedup:.3f} is below {args.require_speedup}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
