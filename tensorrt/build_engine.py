"""Build FP16 and INT8 TensorRT engines for the conv-bias-ReLU-residual block.

Exits 0 with a SKIP line when TensorRT or a CUDA Python binding is missing.
"""

import argparse
import sys
from pathlib import Path


def skip(message):
    print(f"SKIP: {message}")
    return 0


class EntropyCalibrator:
    def __init__(self, batches, cache_path):
        import tensorrt as trt

        class _Calibrator(trt.IInt8EntropyCalibrator2):
            def __init__(self, batches, cache_path):
                super().__init__()
                self.batches = batches
                self.cache_path = Path(cache_path)
                self.index = 0
                self.device_mem = self._alloc(batches[0].nbytes)

            def _alloc(self, nbytes):
                try:
                    from cuda.bindings import runtime as cudart

                    err, ptr = cudart.cudaMalloc(nbytes)
                    if err != cudart.cudaError_t.cudaSuccess:
                        raise RuntimeError(str(err))
                    self._runtime = cudart
                    return ptr
                except ImportError:
                    import pycuda.autoinit  # noqa: F401
                    import pycuda.driver as cuda

                    self._runtime = None
                    self._pycuda = cuda
                    return cuda.mem_alloc(nbytes)

            def get_batch_size(self):
                return 1

            def get_batch(self, names):
                del names
                if self.index >= len(self.batches):
                    return None
                host = self.batches[self.index]
                self.index += 1
                if self._runtime is None:
                    self._pycuda.memcpy_htod(self.device_mem, host)
                    return [int(self.device_mem)]
                err = self._runtime.cudaMemcpy(
                    self.device_mem,
                    host.ctypes.data,
                    host.nbytes,
                    self._runtime.cudaMemcpyKind.cudaMemcpyHostToDevice,
                )
                if isinstance(err, tuple):
                    err = err[0]
                if err != self._runtime.cudaError_t.cudaSuccess:
                    raise RuntimeError(str(err))
                return [int(self.device_mem)]

            def read_calibration_cache(self):
                if self.cache_path.is_file():
                    return self.cache_path.read_bytes()
                return None

            def write_calibration_cache(self, cache):
                self.cache_path.write_bytes(cache)

        self.impl = _Calibrator(batches, cache_path)

    def __getattr__(self, name):
        return getattr(self.impl, name)


def build_engine(onnx_path, out_path, fp16, int8, batches):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)
    onnx_bytes = Path(onnx_path).read_bytes()
    if not parser.parse(onnx_bytes):
        for i in range(parser.num_errors):
            print(parser.get_error(i), file=sys.stderr)
        return False
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if int8 and builder.platform_has_fast_int8:
        config.set_flag(trt.BuilderFlag.INT8)
        cache = out_path.with_suffix(".calibration")
        config.int8_calibrator = EntropyCalibrator(batches, cache).impl
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        print(f"failed to build {out_path}", file=sys.stderr)
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(serialized)
    print(f"wrote {out_path}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("engines"))
    parser.add_argument("--batches", type=int, default=8)
    args = parser.parse_args()
    try:
        import numpy as np
        import tensorrt  # noqa: F401
    except ImportError:
        return skip("TensorRT is not installed")
    try:
        import cuda.bindings.runtime  # noqa: F401
    except ImportError:
        try:
            import pycuda.driver  # noqa: F401
        except ImportError:
            return skip("a CUDA Python binding (cuda-python or pycuda) is not installed")

    channels = 16
    spatial = 56
    batches = [np.random.randn(1, channels, spatial, spatial).astype(np.float32) for _ in range(args.batches)]
    fp16_ok = build_engine(args.onnx, args.out_dir / "block_fp16.plan", True, False, batches)
    int8_ok = build_engine(args.onnx, args.out_dir / "block_int8.plan", True, True, batches)
    return 0 if fp16_ok and int8_ok else 1


if __name__ == "__main__":
    sys.exit(main())
