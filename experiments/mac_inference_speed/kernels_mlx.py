"""Time the encoder's dominant kernels with MLX: a linear layer and masked self-attention.

Mirrors ``kernels_torch.py`` so both frameworks are measured on the same shapes and machine.
"""

import time
from collections.abc import Callable

import mlx.core as mx
import typer

app = typer.Typer(add_completion=False)


def seconds(function: Callable[[], mx.array], repeats: int = 10) -> float:
    """Return the median seconds of ``function`` over ``repeats`` evaluated calls."""
    mx.eval(function())
    times = []
    for _ in range(repeats):
        tic = time.perf_counter()
        mx.eval(function())
        times.append(time.perf_counter() - tic)
    return sorted(times)[len(times) // 2]


@app.command()
def main(batch: int = 128, peaks: int = 800, dim: int = 512, heads: int = 8) -> None:
    """Print TFLOPS of the linear layer and attention of one encoder layer per dtype."""
    scale = (dim // heads) ** -0.5
    for dtype in (mx.float32, mx.float16, mx.bfloat16):
        x = mx.random.normal((batch * peaks, dim)).astype(dtype)
        w = mx.random.normal((4 * dim, dim)).astype(dtype)
        linear = seconds(lambda: x @ w.T)
        q = mx.random.normal((batch, heads, peaks, dim // heads)).astype(dtype)
        mask = mx.where(mx.arange(peaks) < peaks // 2, 0.0, -mx.inf).astype(dtype).reshape(1, 1, 1, peaks)
        mask = mx.broadcast_to(mask, (batch, 1, 1, peaks))
        masked = seconds(lambda: mx.fast.scaled_dot_product_attention(q, q, q, scale=scale, mask=mask))
        plain = seconds(lambda: mx.fast.scaled_dot_product_attention(q, q, q, scale=scale))
        linear_flops = 2 * batch * peaks * dim * 4 * dim
        attention_flops = 4 * batch * heads * peaks * peaks * (dim // heads)
        print(
            f"mlx {dtype!s:15s} linear {linear_flops / linear / 1e12:6.2f} TFLOPS | "
            f"sdpa masked {attention_flops / masked / 1e12:6.2f} TFLOPS ({masked * 1e3:7.1f} ms) | "
            f"sdpa no mask {attention_flops / plain / 1e12:6.2f} TFLOPS ({plain * 1e3:7.1f} ms)"
        )


if __name__ == "__main__":
    app()
