"""Conv-bias-ReLU-residual block used by the TensorRT engine build.

Running this file exports ONNX when PyTorch is installed. Without PyTorch it
prints SKIP and exits 0.
"""

import sys
from pathlib import Path


def build_module(channels):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)

        def forward(self, x):
            return torch.relu(self.conv(x)) + x

    return Block(channels).eval()


def export_onnx(path, channels=16, spatial=56):
    import torch

    model = build_module(channels)
    sample = torch.randn(1, channels, spatial, spatial)
    torch.onnx.export(
        model,
        sample,
        str(path),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )
    return path


def main():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("SKIP: PyTorch is not installed")
        return 0
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("resnet_block.onnx")
    export_onnx(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
