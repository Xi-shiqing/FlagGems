"""Protenix fused-operation equivalents composed from FlagGems device operators."""

import torch
import torch.nn.functional as F

from flag_gems.ops.mm import general_mm
from flag_gems.ops.triangle_attention import triangle_attention


def protenix_triangle_attention(q, k, v, bias, mask, scale):
    """Apply the Protenix scale before the FP32 pair bias."""
    if q.ndim == 4:
        q, k, v = (t.unsqueeze(0) for t in (q, k, v))
    if bias.ndim == 4:
        bias = bias.unsqueeze(0)
    if mask.ndim == 4:
        mask = mask.unsqueeze(0)
    if torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        q, k, v = (t.to(dtype) for t in (q, k, v))
    additive = torch.zeros_like(mask, dtype=torch.float32).masked_fill(
        ~mask, float("-inf")
    )
    precision = (
        "tf32"
        if q.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32
        else "ieee"
    )
    return triangle_attention(
        q, k, v, additive, bias, precision=precision, layout="BNHSD", scale=scale
    )


def _native_norm(x, shape, weight, bias, eps):
    with torch.autocast("cuda", enabled=False):
        return torch.ops.aten.native_layer_norm.default(x, shape, weight, bias, eps)[0]


def _affine_rows(x, weight, bias, eps, tile=None):
    return _native_norm(x, (x.shape[-1],), weight, bias, eps)


def protenix_layer_norm(x, normalized_shape, weight, bias, eps):
    """Preserve the input and affine dtypes of Protenix FusedLayerNorm."""
    w = None if weight is None else weight.to(x.dtype)
    b = None if bias is None else bias.to(x.dtype)
    if (
        x.ndim
        and tuple(normalized_shape) == (x.shape[-1],)
        and x.dtype == torch.bfloat16
    ):
        return _affine_rows(x, w, b, eps)
    return _native_norm(x, normalized_shape, w, b, eps)


class _LinearFP32Output(torch.autograd.Function):
    """Keep the BF16 matrix inputs and the FP32 accumulator for the gate epilogue."""

    @staticmethod
    def forward(ctx, x, weight):
        flat = x.reshape(-1, x.shape[-1])
        m, k = flat.shape
        n = weight.shape[0]
        out = torch.empty((m, n), device=x.device, dtype=torch.float32)
        general_mm(flat, weight.T, out, m, n, k)
        ctx.save_for_backward(flat, weight)
        ctx.input_shape = x.shape
        return out.reshape(*x.shape[:-1], n)

    @staticmethod
    def backward(ctx, grad):
        flat, weight = ctx.saved_tensors
        g = grad.reshape(-1, weight.shape[0]).to(flat.dtype)
        with torch.autocast("cuda", enabled=False):
            gx = (
                (g @ weight).reshape(ctx.input_shape)
                if ctx.needs_input_grad[0]
                else None
            )
            gw = g.T @ flat if ctx.needs_input_grad[1] else None
        return gx, gw


def protenix_triangle_multiplicative(
    x,
    direction,
    mask,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    g_in_weight,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    g_out_weight,
    eps,
):
    """Apply incoming or outgoing channel-wise BMM with the two original gates."""
    if direction not in ("incoming", "outgoing"):
        raise ValueError(direction)
    dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else x.dtype
    )
    prefix = x.shape[:-3]
    rows, cols, channels = x.shape[-3:]
    if rows != cols:
        raise ValueError("triangle multiplication requires square pair features")

    def norm(t, weight, bias):
        if _PPU_BF16_NORM is not None:
            normalized = _PPU_BF16_NORM(t, weight, bias, eps)
            if normalized is not None:
                return normalized
        return _native_norm(
            t.float(), t.shape[-1:], weight.float(), bias.float(), eps
        ).to(t.dtype)

    fp32_projection = rows > 100 and dtype in (torch.bfloat16, torch.float16)

    def gated_project(a, b, w, g, mask):
        if (
            _PPU_GATE_EPILOGUE is not None
            and dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        ):
            result = _PPU_GATE_EPILOGUE(a, b, w, g, mask, fp32_projection)
            if result is not None:
                return result
        value = project(a, w) * project(b, g).sigmoid()
        if mask is not None:
            value = value * mask.to(dtype).unsqueeze(-1)
        return value

    def project(t, weight):
        a, w = t.to(dtype), weight.to(dtype)
        if fp32_projection:
            return _LinearFP32Output.apply(a, w)
        return F.linear(a, w)

    with torch.autocast("cuda", enabled=False):
        z = norm(x, norm_in_weight, norm_in_bias)
        packed = gated_project(z, z, p_in_weight, g_in_weight, mask)
        a, b = packed.to(dtype).chunk(2, dim=-1)
        a = a.transpose(-1, -2).transpose(-2, -3).reshape(-1, rows, cols)
        b = b.transpose(-1, -2).transpose(-2, -3).reshape(-1, rows, cols)
        if direction == "outgoing":
            b = b.transpose(-1, -2)
        else:
            a = a.transpose(-1, -2)
        contract = (
            torch.bmm(a, b)
            .reshape(*prefix, packed.shape[-1] // 2, rows, cols)
            .transpose(-3, -2)
            .transpose(-2, -1)
        )
        normalized = norm(contract, norm_out_weight, norm_out_bias)
        return gated_project(normalized, z, p_out_weight, g_out_weight, None).to(dtype)


def protenix_dropout_add_rowwise(residual, x, p_drop, training):
    """Share the dropout mask across the row dimension."""
    if not training or p_drop == 0:
        return residual + x
    shape = list(x.shape)
    shape[-3] = 1
    ones = x.new_ones(shape)
    _, keep = torch.ops.aten.native_dropout.default(ones, p_drop, True)
    scale = 0.0 if p_drop == 1 else 1.0 / (1.0 - p_drop)
    return (residual.float() + torch.where(keep, x.float() * scale, 0.0)).to(
        residual.dtype
    )


_PPU_BF16_NORM = None

_PPU_GATE_EPILOGUE = None
