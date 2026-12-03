#!/usr/bin/env python3
"""Check fuselane_conv against a NumPy direct convolution and a SciPy FFT convolution.

FP32 results must match both references at atol 1e-4. ResNet-50 3x3 maps are
checked against NumPy only; the FFT reference is used on the small and medium
shapes. The LCG fill matches fuselane::fill_lcg.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ATOL = 1e-4


def fill_lcg(count, seed):
    state = seed & 0xFFFFFFFF
    out = np.empty(count, dtype=np.float32)
    scale = np.float32(1.0 / 16777216.0)
    half = np.float32(0.5)
    amp = np.float32(0.05)
    for i in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        unit = np.float32(np.float32(state >> 8) * scale - half)
        out[i] = np.float32(unit * amp)
    return out


def numpy_conv(x, weight, stride, pad):
    x = np.asarray(x, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    n, channels, height, width = x.shape
    k, _, r, s = weight.shape
    padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out_h = (height + 2 * pad - r) // stride + 1
    out_w = (width + 2 * pad - s) // stride + 1
    patches = []
    for ry in range(r):
        for rx in range(s):
            patch = padded[:, :, ry : ry + out_h * stride : stride, rx : rx + out_w * stride : stride]
            patches.append(patch)
    column = np.stack(patches, axis=2)
    matrix = column.transpose(0, 3, 4, 1, 2).reshape(n, out_h * out_w, channels * r * s)
    out = matrix @ weight.reshape(k, channels * r * s).T
    return out.reshape(n, out_h, out_w, k).transpose(0, 3, 1, 2)


def scipy_conv(x, weight, stride, pad):
    from scipy.signal import fftconvolve

    x = np.asarray(x, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    n, channels, height, width = x.shape
    k, _, r, s = weight.shape
    padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out_h = (height + 2 * pad - r) // stride + 1
    out_w = (width + 2 * pad - s) // stride + 1
    out = np.zeros((n, k, out_h, out_w), dtype=np.float64)
    for ni in range(n):
        for ki in range(k):
            acc = None
            for ci in range(channels):
                kernel = np.ascontiguousarray(weight[ki, ci, ::-1, ::-1])
                full = fftconvolve(padded[ni, ci], kernel, mode="valid")
                acc = full if acc is None else acc + full
            out[ni, ki] = acc[::stride, ::stride][:out_h, :out_w]
    return out


def run_conv(binary, mode, shape, seed, output):
    cmd = [
        str(binary),
        "--mode",
        mode,
        "--seed",
        str(seed),
        "--output",
        str(output),
        "--n",
        str(shape["n"]),
        "--c",
        str(shape["c"]),
        "--h",
        str(shape["h"]),
        "--w",
        str(shape["w"]),
        "--k",
        str(shape["k"]),
        "--r",
        str(shape["r"]),
        "--s",
        str(shape["s"]),
        "--stride",
        str(shape["stride"]),
        "--pad",
        str(shape["pad"]),
    ]
    subprocess.check_call(cmd)


def load_output(path, shape):
    out_h = (shape["h"] + 2 * shape["pad"] - shape["r"]) // shape["stride"] + 1
    out_w = (shape["w"] + 2 * shape["pad"] - shape["s"]) // shape["stride"] + 1
    count = shape["n"] * shape["k"] * out_h * out_w
    data = np.fromfile(path, dtype=np.float32)
    if data.size != count:
        raise RuntimeError(f"{path} has {data.size} floats, expected {count}")
    return data.reshape(shape["n"], shape["k"], out_h, out_w)


def inputs_for(shape, seed):
    x = fill_lcg(shape["n"] * shape["c"] * shape["h"] * shape["w"], seed)
    w = fill_lcg(shape["k"] * shape["c"] * shape["r"] * shape["s"], seed + 1)
    x = x.reshape(shape["n"], shape["c"], shape["h"], shape["w"])
    w = w.reshape(shape["k"], shape["c"], shape["r"], shape["s"])
    bias = fill_lcg(shape["k"], seed + 2)
    out_h = (shape["h"] + 2 * shape["pad"] - shape["r"]) // shape["stride"] + 1
    out_w = (shape["w"] + 2 * shape["pad"] - shape["s"]) // shape["stride"] + 1
    residual = fill_lcg(shape["n"] * shape["k"] * out_h * out_w, seed + 3)
    residual = residual.reshape(shape["n"], shape["k"], out_h, out_w)
    return x, w, bias, residual


def compare(name, got, ref):
    if not np.allclose(got, ref, rtol=0.0, atol=ATOL):
        diff = np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64)))
        print(f"FAIL {name} max_abs={diff}", file=sys.stderr)
        return False
    print(f"ok {name}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default=os.environ.get("FUSELANE_CONV", str(ROOT / "build" / "fuselane_conv")))
    args = parser.parse_args()
    binary = Path(args.binary)
    if not binary.is_file():
        print(f"missing {binary}; build fuselane_conv first", file=sys.stderr)
        return 1

    small = [
        dict(n=1, c=3, h=8, w=8, k=4, r=3, s=3, stride=1, pad=1),
        dict(n=1, c=2, h=9, w=11, k=3, r=3, s=3, stride=2, pad=1),
    ]
    medium = dict(n=2, c=8, h=16, w=16, k=8, r=3, s=3, stride=1, pad=1)
    resnet = [
        dict(name="layer1_3x3", n=1, c=64, h=56, w=56, k=64, r=3, s=3, stride=1, pad=1),
        dict(name="layer2_3x3", n=1, c=128, h=28, w=28, k=128, r=3, s=3, stride=1, pad=1),
        dict(name="layer3_3x3", n=1, c=256, h=14, w=14, k=256, r=3, s=3, stride=1, pad=1),
        dict(name="layer4_3x3", n=1, c=512, h=7, w=7, k=512, r=3, s=3, stride=1, pad=1),
    ]
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cases = [("small0", small[0]), ("small1", small[1]), ("medium", medium)]
        for name, shape in cases:
            x, w, bias, residual = inputs_for(shape, 1)
            direct = numpy_conv(x, w, shape["stride"], shape["pad"])
            fft = scipy_conv(x, w, shape["stride"], shape["pad"])
            for mode in ("naive", "tiled"):
                path = tmp / f"{name}_{mode}.bin"
                run_conv(binary, mode, shape, 1, path)
                got = load_output(path, shape)
                ok = compare(f"{name} {mode} numpy", got, direct) and ok
                ok = compare(f"{name} {mode} scipy-fft", got, fft) and ok
            fused_path = tmp / f"{name}_fused.bin"
            run_conv(binary, "fused", shape, 1, fused_path)
            fused = load_output(fused_path, shape)
            pre = direct + bias.reshape(1, -1, 1, 1)
            fused_ref = np.maximum(pre, 0.0) + residual
            ok = compare(f"{name} fused numpy", fused, fused_ref) and ok

        for shape in resnet:
            x, w, _, _ = inputs_for(shape, 1)
            direct = numpy_conv(x, w, shape["stride"], shape["pad"])
            path = tmp / f"{shape['name']}.bin"
            run_conv(binary, "tiled", shape, 1, path)
            got = load_output(path, shape)
            ok = compare(f"{shape['name']} tiled numpy", got, direct) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        import numpy as np
        import scipy.signal  # noqa: F401
    except ImportError:
        print("numpy and scipy are required: pip install -r python/requirements.txt", file=sys.stderr)
        sys.exit(1)
    globals()["np"] = np
    sys.exit(main())
