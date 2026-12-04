"""RMSNorm forward/backward in Triton.

Forward: one program per row; the row is loaded once and the reciprocal RMS (rstd) is stored
as fp32 so the backward pass never recomputes the reduction.

Backward: a persistent grid (~2 programs per SM) where each program walks a contiguous block
of rows. dx is written per row; dweight = sum_rows(dy * x_hat) is accumulated in fp32
registers, written once per program as a partial row, and the small [grid, H] partial buffer
is reduced at the end. This avoids atomics and keeps the bf16 weight gradient exact to fp32.
"""
import functools

import torch
import triton
import triton.language as tl


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _num_warps(block: int) -> int:
    if block <= 1024:
        return 4
    if block <= 4096:
        return 8
    return 16


@triton.jit
def _rmsnorm_fwd_kernel(X, W, Y, RSTD, stride_x, stride_y, H, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / H + eps)
    tl.store(RSTD + row, rstd)
    tl.store(Y + row * stride_y + cols, (x * rstd * w).to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_bwd_kernel(DY, X, W, RSTD, DX, DW_PART, stride, N, H, rows_per_prog,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    dw = tl.zeros([BLOCK], dtype=tl.float32)
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, N)
    for row in range(row_start, row_end):
        off = row.to(tl.int64) * stride + cols
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + off, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + row)
        x_hat = x * rstd
        wdy = w * dy
        c = tl.sum(x_hat * wdy, axis=0) / H
        dx = (wdy - x_hat * c) * rstd
        tl.store(DX + off, dx.to(DX.dtype.element_ty), mask=mask)
        dw += dy * x_hat
    tl.store(DW_PART + pid.to(tl.int64) * H + cols, dw, mask=mask)


def rmsnorm_fwd(x: torch.Tensor, w: torch.Tensor, eps: float):
    """x: contiguous [N, H]. Returns (y [N, H], rstd [N] fp32)."""
    N, H = x.shape
    block = triton.next_power_of_2(H)
    y = torch.empty_like(x)
    rstd = torch.empty(N, device=x.device, dtype=torch.float32)
    if N == 0:
        return y, rstd
    _rmsnorm_fwd_kernel[(N,)](x, w, y, rstd, x.stride(0), y.stride(0), H, eps,
                              BLOCK=block, num_warps=_num_warps(block))
    return y, rstd


def rmsnorm_bwd(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor):
    """dy, x: contiguous [N, H]. Returns (dx [N, H], dw [H] in w.dtype)."""
    N, H = x.shape
    if N == 0:
        return torch.empty_like(x), torch.zeros_like(w)
    block = triton.next_power_of_2(H)
    sms = _sm_count(x.device.index if x.device.index is not None else torch.cuda.current_device())
    grid = max(1, min(N, 2 * sms))
    rows_per_prog = triton.cdiv(N, grid)
    grid = triton.cdiv(N, rows_per_prog)
    dx = torch.empty_like(x)
    dw_part = torch.empty(grid, H, device=x.device, dtype=torch.float32)
    _rmsnorm_bwd_kernel[(grid,)](dy, x, w, rstd, dx, dw_part, x.stride(0), N, H, rows_per_prog,
                                 BLOCK=block, num_warps=_num_warps(block))
    return dx, dw_part.sum(0).to(w.dtype)
