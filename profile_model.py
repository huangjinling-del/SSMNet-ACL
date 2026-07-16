from __future__ import annotations

import argparse
import time

import torch

from ssmnet.factory import build_model
from ssmnet.utils import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile SSMNet parameters and latency")
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()

    config = load_yaml(args.config)
    device = torch.device(args.device)
    model = build_model(config).to(device).eval()
    pre = config.get("preprocessing", {})
    slices = int(pre.get("num_slices", 32))
    size = int(pre.get("image_size", 224))
    x = torch.randn(1, slices, 3, size, size, device=device)
    parameters = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters={parameters:,}")
    print(f"trainable_parameters={trainable:,}")

    with torch.inference_mode():
        for _ in range(args.warmup):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(args.iterations):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    print(f"mean_inference_ms={elapsed * 1000 / args.iterations:.3f}")
    if device.type == "cuda":
        print(f"peak_gpu_memory_mb={torch.cuda.max_memory_allocated() / 1024**2:.2f}")

    try:
        from fvcore.nn import FlopCountAnalysis

        flops = FlopCountAnalysis(model, x).total()
        print(f"flops={flops:,.0f}")
    except Exception as exc:
        print(f"FLOPs unavailable ({exc}). Install fvcore and retry.")


if __name__ == "__main__":
    main()
