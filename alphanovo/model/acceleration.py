"""Training-only CUDA kernels for packed attention and SwiGLU."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable
from torch.utils import deterministic

from alphanovo.model.packing import PackedQueries

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    _AVAILABLE = False
else:
    _AVAILABLE = torch.version.cuda is not None

_enabled = ContextVar("fast_cuda", default=False)

if _AVAILABLE:

    @triton.jit
    def _sum_heads(data: tl.tensor, rows: tl.constexpr, groups: tl.constexpr) -> tl.tensor:
        # Preserve the vectorized FP32 reduction order of torch's broadcast backward.
        if groups == 1:
            data = tl.sum(tl.reshape(data, (rows, 2, 4, 16)), axis=1)
        pairs = tl.reshape(data, (rows, 2, 2, groups * 16))
        left, right = tl.split(tl.permute(pairs, (0, 2, 3, 1)))
        a, b = tl.split(tl.permute(left, (0, 2, 1)))
        c, d = tl.split(tl.permute(right, (0, 2, 1)))
        return a + b + c + d

    @triton.jit
    def _rotate(  # noqa: PLR0913
        x: tl.tensor,
        basis: tl.tensor,
        out: tl.tensor,
        grad: tl.tensor,
        dbasis: tl.tensor,
        n: int,
        stride: tl.constexpr,
        groups: tl.constexpr,
        rows: tl.constexpr,
    ) -> None:
        start = tl.program_id(0) * rows
        pair = tl.arange(0, rows * 128)
        row = start + pair // 128
        offset = row * stride + (pair // 16 % groups) * 32 + pair % 16
        sin = tl.load(basis + offset, mask=row < n, other=0.0)
        cos = tl.load(basis + offset + 16, mask=row < n, other=1.0)

        # Only the first 32 channels rotate. The other half passes through unchanged.
        lane = tl.arange(0, rows * 256)
        i = start * 512 + lane // 32 * 64 + lane % 32
        valid = i < n * 512
        data = tl.load(x + i, valid, 0.0).to(tl.float32)
        a, b = tl.split(tl.reshape(data, (rows * 128, 2)))
        if grad is None:
            even = tl.fma(a, cos, -b * sin)
            odd = tl.fma(b, cos, a * sin)
            tail = tl.load(x + i + 32, valid, 0.0)
        else:
            dy = tl.load(grad + i, valid, 0.0).to(tl.float32)
            u, v = tl.split(tl.reshape(dy, (rows * 128, 2)))
            even = tl.fma(u, cos, v * sin)
            odd = tl.fma(v, cos, -u * sin)
            tail = tl.load(grad + i + 32, valid, 0.0)
            ds = _sum_heads(a * v - b * u, rows, groups)
            dc = _sum_heads(a * u + b * v, rows, groups)
            r = start + tl.arange(0, rows)[:, None]
            c = tl.arange(0, groups * 16)[None, :]
            dest = r * groups * 32 + c // 16 * 32 + c % 16
            tl.store(dbasis + dest, ds, mask=r < n)
            tl.store(dbasis + dest + 16, dc, mask=r < n)
        tl.store(out + i, tl.reshape(tl.join(even, odd), (rows * 256,)), mask=valid)
        tl.store(out + i + 32, tail, mask=valid)

    @triton.jit
    def _gated(  # noqa: PLR0913
        gate: tl.tensor, up: tl.tensor, grad: tl.tensor, output: tl.tensor, dup: tl.tensor, n: int, block: tl.constexpr
    ) -> None:
        idx = tl.program_id(0) * block + tl.arange(0, block)
        active = idx < n
        a = tl.load(gate + idx, active, 0.0).to(tl.float32)
        b = tl.load(up + idx, active, 0.0).to(tl.float32)
        denom = 1.0 + libdevice.exp(-a)
        # Round at the same boundaries as F.silu(gate) * up in BF16.
        value = tl.div_rn(a, denom).to(tl.bfloat16).to(tl.float32)
        if grad is None:
            tl.store(output + idx, value * b, active)
        else:
            d = tl.load(grad + idx, active, 0.0).to(tl.float32)
            sigmoid = tl.div_rn(1.0, denom)
            dv = (d * b).to(tl.bfloat16).to(tl.float32)
            tl.store(output + idx, dv * sigmoid * (1.0 + a * (1.0 - sigmoid)), active)
            tl.store(dup + idx, d * value, active)

    @triton.jit
    def _write_rows(  # noqa: PLR0913
        x: tl.tensor,
        y: tl.tensor,
        z: tl.tensor,
        rows: tl.tensor,
        out: tl.tensor,
        width: tl.constexpr,
        block: tl.constexpr,
    ) -> None:
        dst = tl.program_id(0)
        src = dst if rows is None else tl.load(rows + dst)
        col = tl.arange(0, block)
        valid = (src >= 0) & (col < width)
        pos = src * width + col
        value = tl.load(x + pos, valid, 0.0)
        if y is not None:
            value = value.to(tl.float32) + tl.load(y + pos, valid, 0.0).to(tl.float32)
        if z is not None:
            value += tl.load(z + pos, valid, 0.0).to(tl.float32)
        tl.store(out + dst * width + col, value, col < width)


def enabled() -> bool:
    """Leave validation in inference mode on the standard implementation."""
    return _enabled.get() and not torch.is_inference_mode_enabled()


def bf16_enabled() -> bool:
    """Limit model kernels to BF16 autocast, including the no-grad teacher forward."""
    return enabled() and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16


def require_cuda() -> None:
    """Check optional dependencies before starting the data loaders."""
    if not _AVAILABLE or not torch.cuda.is_available():
        raise RuntimeError("Fast CUDA training requires NVIDIA GPUs and Triton with CUDA libdevice.")


@contextmanager
def fast_cuda() -> Iterator[None]:
    """Run packed BF16 training with fused kernels and skip sentinel writes to empty tensors.

    PyTorch's sentinel setting is process-wide. Each Lightning process owns one
    GPU and restores the caller's setting even if training raises.
    """
    require_cuda()
    previous = deterministic.fill_uninitialized_memory
    token = _enabled.set(True)
    try:
        deterministic.fill_uninitialized_memory = False
        yield
    finally:
        _enabled.reset(token)
        deterministic.fill_uninitialized_memory = previous


class Rotate(torch.autograd.Function):
    """Rotate 32 of 64 channels in eight heads and differentiate the learned mass basis."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, basis: Tensor) -> Tensor:
        if not (
            x.is_cuda
            and x.is_contiguous()
            and x.dtype == torch.bfloat16
            and x.shape == (len(x), 8, 64)
            and 0 < x.numel() < 2**31
            and basis.device == x.device
            and basis.dtype == torch.float32
            and basis.stride()[1:] == (32, 1)
            and basis.shape in {(len(x), 1, 32), (len(x), 2, 32)}
        ):
            raise ValueError(
                "Expected contiguous BF16 packed heads (N, 8, 64) and FP32 basis (N, 1 or 2, 32) on one GPU. "
                f"Got heads {x.shape}, {x.dtype}, strides {x.stride()} and basis {basis.shape}, "
                f"{basis.dtype}, strides {basis.stride()}."
            )
        ctx.save_for_backward(x, basis)
        return Rotate._run(x, basis, None, None)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, Tensor]:
        x, basis = ctx.saved_tensors
        dbasis = basis.new_empty(basis.shape)
        return Rotate._run(x, basis, grad.contiguous(), dbasis), dbasis

    @staticmethod
    def _run(x: Tensor, basis: Tensor, grad: Tensor | None, dbasis: Tensor | None) -> Tensor:
        out = torch.empty_like(x)
        _rotate[(triton.cdiv(len(x), 4),)](
            x, basis, out, grad, dbasis, len(x), basis.stride(0), basis.shape[1], 4, enable_fp_fusion=False
        )
        return out


def _rows(x: Tensor, rows: Tensor | None, y: Tensor | None = None, z: Tensor | None = None) -> Tensor:
    """Restore padded rows when needed and accumulate projection gradients in FP32."""
    if rows is None and y is None:
        return x
    n = len(x) if rows is None else len(rows)
    width = x.shape[1]
    result = x.new_empty((n, width), dtype=x.dtype if y is None else torch.float32)
    _write_rows[(n,)](x, y, z, rows, result, width, triton.next_power_of_2(width), enable_fp_fusion=False)
    return result


class QKVInputs(torch.autograd.Function):
    """Share one activation cast while retaining the FP32 gradient sum in reverse projection order."""

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if x.ndim != 2 or x.numel() >= 2**31:
            raise ValueError("Packed QKV inputs must be 2-D and fit in 32-bit indices.")
        shared = x.bfloat16()
        return shared, shared.view_as(x), shared.view_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return _rows(v.contiguous(), None, k.contiguous(), q.contiguous())


class SwiGLU(torch.autograd.Function):
    """Evaluate the gated block on packed rows and keep the original weight-gradient reductions."""

    @staticmethod
    def forward(  # noqa: PLR0913
        ctx: Any, x: Tensor, gate: Tensor, up: Tensor, down: Tensor, queries: PackedQueries | None
    ) -> Tensor:
        if not x.is_cuda or x.dtype != torch.float32:
            raise ValueError("SwiGLU requires FP32 CUDA activations.")
        if x.numel() // x.size(-1) * gate.size(0) >= 2**31:
            raise ValueError("SwiGLU activations must fit in 32-bit indices.")
        indices = rows = None
        if queries is not None and queries.inverse is not None:
            indices, rows = queries.indices, queries.inverse
        base = x.view(-1, x.size(-1)).bfloat16()
        inputs = base if indices is None else base.index_select(0, indices)
        a = inputs @ gate.T
        b = inputs @ up.T
        hidden = torch.empty_like(a)
        _gated[(triton.cdiv(a.numel(), 1024),)](a, b, None, hidden, None, a.numel(), 1024, enable_fp_fusion=False)
        ctx.save_for_backward(base, gate, up, down, indices, rows, a, b, hidden)
        return _rows(hidden @ down.T, rows).view_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, None]:
        base, gate, up, down, indices, rows, a, b, hidden = ctx.saved_tensors
        dy = grad.reshape_as(base).contiguous()
        dh = (dy if indices is None else dy.index_select(0, indices)) @ down
        dw_down = dy.T @ _rows(hidden, rows)
        da, db = torch.empty_like(a), torch.empty_like(b)
        _gated[(triton.cdiv(a.numel(), 1024),)](a, b, dh, da, db, a.numel(), 1024, enable_fp_fusion=False)
        dw_gate = _rows(da, rows).T @ base
        dw_up = _rows(db, rows).T @ base
        dx = _rows(db @ up, rows, da @ gate)
        return dx.view_as(grad), dw_gate, dw_up, dw_down, None
