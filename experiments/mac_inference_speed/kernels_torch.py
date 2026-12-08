"""Time the encoder's dominant kernels with PyTorch on one device: a linear layer and masked self-attention.

The shapes are those of one encoder layer at the given batch size and peak count, so the throughput can be
compared directly with ``kernels_mlx.py`` on the same machine.
"""

import time
from collections.abc import Callable

import torch
import torch.nn.functional as F  # noqa: N812
import typer

app = typer.Typer(add_completion=False)


def seconds(device: str, function: Callable[[], object], repeats: int = 10) -> float:
    """Return the median seconds of ``function`` over ``repeats`` synchronised calls."""
    function()
    torch.mps.synchronize() if device == "mps" else None
    times = []
    for _ in range(repeats):
        tic = time.perf_counter()
        function()
        torch.mps.synchronize() if device == "mps" else None
        times.append(time.perf_counter() - tic)
    return sorted(times)[len(times) // 2]


@app.command()
def main(device: str = "mps", batch: int = 128, peaks: int = 800, dim: int = 512, heads: int = 8) -> None:
    """Print TFLOPS of the linear layer and attention of one encoder layer per dtype."""
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(batch * peaks, dim, device=device, dtype=dtype)
        w = torch.randn(4 * dim, dim, device=device, dtype=dtype)
        linear = seconds(device, lambda: F.linear(x, w))
        q = torch.randn(batch, heads, peaks, dim // heads, device=device, dtype=dtype)
        mask = torch.zeros(batch, 1, 1, peaks, device=device, dtype=dtype)
        mask[..., peaks // 2 :] = -torch.inf
        masked = seconds(device, lambda: F.scaled_dot_product_attention(q, q, q, attn_mask=mask))
        plain = seconds(device, lambda: F.scaled_dot_product_attention(q, q, q))
        linear_flops = 2 * batch * peaks * dim * 4 * dim
        attention_flops = 4 * batch * heads * peaks * peaks * (dim // heads)
        print(
            f"torch {device} {dtype!s:15s} linear {linear_flops / linear / 1e12:6.2f} TFLOPS | "
            f"sdpa masked {attention_flops / masked / 1e12:6.2f} TFLOPS ({masked * 1e3:7.1f} ms) | "
            f"sdpa no mask {attention_flops / plain / 1e12:6.2f} TFLOPS ({plain * 1e3:7.1f} ms)"
        )


if __name__ == "__main__":
    app()
