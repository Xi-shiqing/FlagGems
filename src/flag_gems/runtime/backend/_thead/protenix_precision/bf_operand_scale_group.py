import triton
import triton.language as tl


@triton.jit
def _group(sum0, a, w):
    x = a.to(tl.float64)
    y = w.to(tl.float64)
    products = x * y
    head_abs = tl.abs(sum0.to(tl.float64))
    head_exp = (head_abs.to(tl.uint64, bitcast=True) >> 52).to(tl.int32)
    ax = (tl.abs(x).to(tl.uint64, bitcast=True) >> 52).to(tl.int32)
    bx = (tl.abs(y).to(tl.uint64, bitcast=True) >> 52).to(tl.int32)
    # Products align before normalization. The old FP32 sum has one fewer guard bit.
    product_exp = tl.max(tl.where((ax != 0) & (bx != 0), ax + bx - 1048, -4096), axis=1)
    unit_bits = tl.maximum(1, tl.maximum(head_exp - 25, product_exp))
    unit = (unit_bits.to(tl.uint64) << 52).to(tl.float64, bitcast=True)
    magnitude = tl.maximum(head_abs, tl.max(tl.abs(products), axis=1))
    terms = (products.to(tl.float64) / unit[:, None]).to(tl.int32)
    head = (sum0.to(tl.float64) / unit).to(tl.int32)
    # For eight products plus the running sum, signed 32 bits suffice.
    aligned = (head.to(tl.float64) + tl.sum(terms.to(tl.float64), axis=1)) * unit
    exact = tl.where(
        magnitude < float("inf"),
        aligned,
        sum0.to(tl.float64) + tl.sum(products.to(tl.float64), axis=1),
    )
    nearest = exact.to(tl.float32)
    overshoot = tl.abs(nearest.to(tl.float64)) > tl.abs(exact)
    return (nearest.to(tl.uint32, bitcast=True) - overshoot.to(tl.uint32)).to(
        tl.float32, bitcast=True
    )
