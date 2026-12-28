#!/usr/bin/env bash
# Keep Protenix's Click option parser, including --option=value and Boolean aliases.
# Use PROTENIX_GEMS_MODE=native for the PPU reference or full for legacy registration.
set -eu
export LAYERNORM_TYPE=torch_layernorm
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for path in "$here/../src" "$here/package"; do
    if [[ -f "$path/flag_gems/patches/protenix.py" ]]; then
        export PROTENIX_GEMS_SRC="$path"
        break
    fi
done
exec "${PYTHON:-python}" -c '
import os
import sys
from functools import wraps
from pathlib import Path

import click
import torch

mode = os.environ.get("PROTENIX_GEMS_MODE", "auto")
if mode not in ("auto", "native", "full"):
    sys.exit("PROTENIX_GEMS_MODE must be auto, native or full")
if mode != "native":
    src = os.environ.get("PROTENIX_GEMS_SRC")
    if src:
        sys.path.insert(0, src)
        sys.meta_path[:] = [f for f in sys.meta_path if type(f).__module__ != "_flag_gems_editable"]
    import flag_gems
    if src and Path(flag_gems.__file__).parent.resolve() != (Path(src) / "flag_gems").resolve():
        sys.exit("Unexpected FlagGems checkout")
    if mode == "full" or flag_gems.vendor_name != "thead":
        flag_gems.enable()
        mode = "full"

from runner.batch_inference import protenix_cli

pred = protenix_cli.commands["pred"]
original = pred.callback

@wraps(original)
def predict(**kwargs):
    if mode == "full":
        return original(**kwargs)
    if kwargs["dtype"] != "fp32" or kwargs["enable_tf32"]:
        if kwargs["dtype"] == "fp32":
            print("TF32 enabled. For strict PPU FP32 pass --enable_tf32 false.", file=sys.stderr)
        if mode == "auto":
            flag_gems.enable()
        return original(**kwargs)
    ctx = click.get_current_context()
    for name in ("triatt_kernel", "trimul_kernel"):
        if ctx.get_parameter_source(name) == click.core.ParameterSource.DEFAULT:
            kwargs[name] = "torch"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if mode == "native":
        return original(**kwargs)
    from flag_gems.patches.protenix import use_protenix_fp32
    from flag_gems.patches.protenix_checkpoint import inference_checkpoint
    with inference_checkpoint(), use_protenix_fp32() as calls:
        print("FlagGems PPU FP32, native GEMMs", file=sys.stderr, flush=True)
        try:
            return original(**kwargs)
        finally:
            print("FlagGems calls", calls, file=sys.stderr, flush=True)

pred.callback = predict
protenix_cli(prog_name="protenix")
' "$@"
