"""Keep original screen order, align the row pitch for corrections and fuse the range check into the packing pass."""

from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from . import fullrange19
from .alignvol19 import _exact
from .paddingvol19 import _screen, eligible


@triton.jit
def _pack(
    X,
    OUT,
    BAD,
    M: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    BS: tl.constexpr,
    ROWS: tl.constexpr,
    SPAN: tl.constexpr,
):
    batch = tl.program_id(2).to(tl.int64)
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    u = tl.program_id(1) * SPAN + tl.arange(0, SPAN)
    f = tl.load(
        X + batch * BS + u[:, None] * M + r[None, :],
        (u[:, None] < K) & (r[None, :] < M),
        0.0,
    )
    mag = f.to(tl.uint16, bitcast=True).to(tl.int32) & 32767
    outside = ((mag < 85 * 128) & (mag != 0)) | (mag >= 169 * 128)
    tl.store(
        OUT + batch * M * WIDTH + r[:, None] * WIDTH + u[None, :],
        tl.trans(f),
        (r[:, None] < M) & (u[None, :] < WIDTH),
    )
    if tl.max(outside.to(tl.int32)) != 0:
        tl.atomic_or(BAD, 1, sem="relaxed")


def _packed(t, bad):
    b, m, k = t.shape
    pitch = triton.cdiv(k, 16) * 16
    out = t.new_empty((b, m, pitch))
    _pack[(triton.cdiv(m, 64), triton.cdiv(k, 32), b)](
        t, out, bad, m, k, pitch, t.stride(0), 64, 32, num_warps=4
    )
    return out


def compute(a, b, out, config):
    batch, m, k = a.shape
    n = b.size(2)
    bm, bn, bk, warps, words, lanes, layout = config
    assert layout == 1
    with torch.cuda.device(a.device):
        bad = torch.zeros(1, device=a.device, dtype=torch.int32)
        flags = torch.empty(
            (batch, m, triton.cdiv(n, 32)), dtype=torch.int32, device=a.device
        )
        aa = _packed(a, bad)
        bb = _packed(b.mT, bad).mT
        _screen[(triton.cdiv(m, bm), triton.cdiv(n, bn), batch)](
            a,
            b,
            out,
            flags,
            m,
            n,
            k,
            a.stride(),
            b.stride(),
            bm,
            bn,
            bk,
            num_warps=warps,
            num_stages=2,
            enable_fp_fusion=False,
        )
        grid = (triton.cdiv(m * triton.cdiv(n, 32), words), batch)
        for fast in (True, False):
            _exact[grid](
                aa,
                bb,
                out,
                flags,
                bad,
                m,
                n,
                aa.size(-1),
                aa.stride(),
                bb.stride(),
                words,
                lanes,
                16,
                fast,
                num_warps=1,
                num_stages=1,
                enable_fp_fusion=False,
            )
        return out


@contextmanager
def install():
    backend = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")

    def wrap(original):
        def dispatch(a, b, out, kernel, **kw):
            if (
                kw.get("bias") is not None
                or kw.get("alpha", 1) != 1
                or kw.get("beta", 0) != 0
                or not eligible(a, b, out)
            ):
                return original(a, b, out, kernel, **kw)
            batch, m, k = a.shape
            n = b.size(2)
            step = max(
                1,
                (64 * 1024**2)
                // (2 * ((k + 15) // 16 * 16) * (m + n) + 4 * m * ((n + 31) // 32)),
            )
            for begin in range(0, batch, step):
                s = slice(begin, min(batch, begin + step))
                compute(a[s], b[s], out[s], (64, 64, 32, 4, 64, 32, 1))
            hits[(batch, m, k, n, 16)] += 1
            return out

        return dispatch

    with ExitStack() as stack:
        hits = stack.enter_context(fullrange19.install())
        for key in ("try_dense_transposed_bf16_bmm", "try_interleaved_bf16_bmm"):
            stack.enter_context(patch.object(backend, key, wrap(getattr(backend, key))))
        yield hits
