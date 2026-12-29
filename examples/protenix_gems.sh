#!/usr/bin/env bash
# Keep Protenix's Click option parser, including --option=value and Boolean aliases.
# native leaves model math unchanged. reference uses the FP16 safeguards with Torch.
# fused keeps native FP16 math and enables only the scoped fusions.
# full keeps legacy global registration.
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
if mode not in ("auto", "native", "reference", "fused", "full"):
    sys.exit("PROTENIX_GEMS_MODE must be auto, native, reference, fused or full")
src = os.environ.get("PROTENIX_GEMS_SRC")


def load_module(name):
    # Load the self-contained inference kernels from the selected checkout.
    from importlib.util import module_from_spec, spec_from_file_location

    path = Path(src) / "flag_gems" / (name + ".py")
    spec = spec_from_file_location("_flaggems_ppu_" + path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_package():
    import flag_gems

    if src and Path(flag_gems.__file__).parent.resolve() != (Path(src) / "flag_gems").resolve():
        sys.exit("Unexpected FlagGems checkout")
    return flag_gems


# The same explicit PPU marker is used by the FlagGems device detector.
direct = mode in ("auto", "fused") and src and "PPU_SDK" in os.environ and "flag_gems" not in sys.modules
if mode not in ("native", "reference"):
    if src:
        sys.path.insert(0, src)
        sys.meta_path[:] = [f for f in sys.meta_path if type(f).__module__ != "_flag_gems_editable"]
    if not direct:
        flag_gems = load_package()
        if mode == "full" or (mode != "fused" and flag_gems.vendor_name != "thead"):
            flag_gems.enable()
            mode = "full"

from runner import batch_inference

protenix_cli = batch_inference.protenix_cli
pred = protenix_cli.commands["pred"]
original = pred.callback


def run_prediction(**kwargs):
    half = kwargs["dtype"] == "fp16"
    if mode == "full" and not half:
        return original(**kwargs)
    ctx = click.get_current_context()
    if mode in ("reference", "fused") and not half:
        raise click.UsageError(f"PROTENIX_GEMS_MODE={mode} requires --dtype fp16")
    # Only replace Click defaults. Explicit options, including --opt=value,
    # still win when their value happens to match the upstream default.
    if half and ctx.get_parameter_source("enable_tf32") == click.core.ParameterSource.DEFAULT:
        kwargs["enable_tf32"] = False
    if not half and (kwargs["dtype"] != "fp32" or kwargs["enable_tf32"]):
        if kwargs["dtype"] == "fp32":
            print("TF32 enabled. For strict PPU FP32 pass --enable_tf32 false.", file=sys.stderr)
        if mode == "auto":
            load_package().enable()
        return original(**kwargs)
    for name in ("triatt_kernel", "trimul_kernel"):
        if ctx.get_parameter_source(name) == click.core.ParameterSource.DEFAULT:
            kwargs[name] = "torch"
    if not kwargs["enable_tf32"]:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if mode in ("native", "full"):
        return original(**kwargs)
    if mode == "reference":
        module = load_module("patches/protenix_fp16")
        with module.native_protenix_fp16() as calls:
            try:
                return original(**kwargs)
            finally:
                print("PPU FP16 reference calls", calls, file=sys.stderr, flush=True)
    fp16_options = {"preserve_native_math": True} if mode == "fused" else {}
    if half and direct and "flag_gems" not in sys.modules:
        kernels = load_module("patches/protenix")
        inference_checkpoint = load_module("patches/protenix_checkpoint").inference_checkpoint
        route = kernels._inference_kernels(32 << 20, half=True, load=load_module, **fp16_options)
        print("FlagGems PPU FP16 scoped imports", file=sys.stderr, flush=True)
    else:
        package = load_package()
        if mode == "fused" and package.vendor_name != "thead":
            raise click.UsageError("PROTENIX_GEMS_MODE=fused requires a T-Head PPU")
        from flag_gems.patches.protenix import use_protenix_fp16, use_protenix_fp32
        from flag_gems.patches.protenix_checkpoint import inference_checkpoint
        route = use_protenix_fp16(**fp16_options) if half else use_protenix_fp32()
    with inference_checkpoint(), route as calls:
        print("FlagGems PPU", kwargs["dtype"].upper(), "native GEMMs", file=sys.stderr, flush=True)
        try:
            return original(**kwargs)
        finally:
            print("FlagGems calls", calls, file=sys.stderr, flush=True)


@wraps(original)
def predict(**kwargs):
    if mode == "full" and flag_gems.vendor_name != "thead":
        return original(**kwargs)
    if kwargs["dtype"] != "fp16":
        return run_prediction(**kwargs)

    # Protenix logs some per-sample errors and then returns normally. Do
    # not treat a swallowed exception or a nonfinite prediction as success.
    import math
    from contextlib import ExitStack
    from unittest.mock import patch
    from runner.inference import InferenceRunner

    infer = InferenceRunner.predict
    err = Path(kwargs["out_dir"]) / "ERR"

    def failures():
        return {p: p.stat().st_mtime_ns for p in err.glob("*.txt")}

    before = failures()
    attempted = completed = 0
    file_failed = False

    def watch_file(stage, is_inference):
        # inference_jsons catches exceptions per file, including failures
        # before predict() or while writing the output of a later file.
        @wraps(stage)
        def watched(*args, **options):
            nonlocal file_failed
            previous = completed
            try:
                if is_inference:
                    # infer_predict removes an empty ERR after each file.
                    err.mkdir(parents=True, exist_ok=True)
                result = stage(*args, **options)
            except Exception:
                file_failed = True
                raise
            if is_inference and completed == previous:
                file_failed = True
            return result

        return watched

    @wraps(infer)
    def checked(self, *args, **options):
        nonlocal attempted, completed
        attempted += 1
        result = infer(self, *args, **options)
        coords = result["coordinate"].detach().cpu()
        scores = result["summary_confidence"]
        keys = ("plddt", "gpde", "ptm", "iptm", "ranking_score")
        if not (
            coords.ndim == 3 and coords.shape[-1] == 3
            and coords.numel() and torch.isfinite(coords).all()
            and len(scores) == len(coords)
            and all(math.isfinite(float(row[k])) for row in scores for k in keys)
        ):
            raise FloatingPointError("Invalid FP16 coordinates or summary confidence")
        completed += 1
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(InferenceRunner, "predict", checked))
        # Older runners can call predict directly without these batch helpers.
        for name in ("preprocess_input", "infer_predict"):
            stage = getattr(batch_inference, name, None)
            if callable(stage):
                wrapped = watch_file(stage, name == "infer_predict")
                stack.enter_context(patch.object(batch_inference, name, wrapped))
        result = run_prediction(**kwargs)
    if file_failed or not completed or completed != attempted or any(
        before.get(path) != stamp for path, stamp in failures().items()
    ):
        raise click.ClickException(f"FP16 prediction failed. Check the run log and {err}.")
    return result

pred.callback = predict
try:
    protenix_cli(prog_name="protenix")
finally:
    pred.callback = original
' "$@"
