"""Exercise the Click launcher without a GPU or a Protenix checkpoint."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def run_cli(tmp_path):
    pytest.importorskip("click")
    original = Path(__file__).resolve().parents[1] / "examples/protenix_gems.sh"
    script = tmp_path / "protenix_gems.sh"
    shutil.copyfile(original, script)
    package = tmp_path / "package" / "flag_gems"
    patches = package / "patches"
    patches.mkdir(parents=True)
    (package / "__init__.py").write_text("""
import os
if os.environ.get("SCENARIO") == "scoped":
    raise RuntimeError("unexpected package-wide import")
vendor_name = os.environ["TEST_VENDOR"]
def enable():
    os.environ["ROUTE"] = "full"
""")
    (patches / "__init__.py").touch()
    (patches / "protenix.py").write_text("""
import os
from contextlib import nullcontext
def _inference_kernels(limit, *, half, load, preserve_native_math=False):
    assert half and limit > 0 and callable(load)
    os.environ["ROUTE"] = "direct-fused" if preserve_native_math else "direct"
    return nullcontext({})
def use_protenix_fp16(*, preserve_native_math=False):
    os.environ["ROUTE"] = "fused" if preserve_native_math else "fp16"
    return nullcontext({})
def use_protenix_fp32():
    os.environ["ROUTE"] = "fp32"
    return nullcontext({})
""")
    (patches / "protenix_checkpoint.py").write_text(
        "from contextlib import nullcontext as inference_checkpoint\n"
    )
    (patches / "protenix_fp16.py").write_text("""
import os
from contextlib import nullcontext
def native_protenix_fp16():
    os.environ["ROUTE"] = "reference"
    return nullcontext({})
""")
    runner = tmp_path / "runner"
    runner.mkdir()
    (runner / "__init__.py").touch()
    (runner / "inference.py").write_text("""
import torch

class InferenceRunner:
    def predict(self, scenario):
        if scenario == "exception":
            raise ValueError("inference failed")
        coords = torch.ones(1, 3, 3)
        if scenario == "coordinate_nan":
            coords[0, 0, 0] = float("nan")
        if scenario == "bad_shape":
            coords = coords[..., :2]
        score = dict(plddt=80, gpde=2, ptm=0.5, iptm=0.2, ranking_score=-1)
        if scenario == "confidence_inf":
            score["ranking_score"] = float("inf")
        return dict(coordinate=coords, summary_confidence=[score])
""")
    (runner / "batch_inference.py").write_text("""
import atexit
import json
import os
from pathlib import Path
import click
from .inference import InferenceRunner

scenario = os.environ["SCENARIO"]
if scenario == "preimport":
    import flag_gems

if scenario != "legacy":
    def preprocess_input(name):
        if name == "batch_preprocess":
            raise ValueError("bad input")
        return name

    def infer_predict(runner, name, out_dir):
        if name == "batch_read":
            raise ValueError("invalid JSON")
        if name == "batch_empty":
            return
        runner.predict(name)
        err = Path(out_dir) / "ERR"
        if name == "batch_dump":
            (err / "failed.txt").write_text("dump error")
        elif err.is_dir() and not list(err.iterdir()):
            err.rmdir()

@click.group()
def protenix_cli():
    pass

@protenix_cli.command()
@click.option("-i", "--input", required=True)
@click.option("-d", "--dtype", default="bf16")
@click.option("--enable_tf32", type=bool, default=True)
@click.option("-o", "--out_dir", default="./output")
@click.option("--trimul_kernel", default="cuequivariance")
@click.option("--triatt_kernel", default="cuequivariance")
def pred(input, dtype, enable_tf32, out_dir, trimul_kernel, triatt_kernel):
    print(json.dumps([os.environ["ROUTE"], dtype, enable_tf32, trimul_kernel, triatt_kernel]))
    if scenario.startswith("batch_"):
        for name in ["valid", scenario]:
            try:
                infer_predict(InferenceRunner(), preprocess_input(name), out_dir)
            except Exception:
                pass
        return
    if scenario != "no_prediction":
        try:
            InferenceRunner().predict(scenario)
            if scenario == "partial":
                InferenceRunner().predict("exception")
        except Exception:
            pass
    if scenario == "dump_error":
        (Path(out_dir) / "ERR" / "new.txt").write_text("dump error")

def bindings():
    return (pred.callback, InferenceRunner.predict, globals().get("preprocess_input"),
            globals().get("infer_predict"))

original_bindings = bindings()
@atexit.register
def restored():
    Path("restored").write_text(str(bindings() == original_bindings))
""")

    def run(*options, scenario="valid", mode="native", vendor="thead", sdk=False):
        err = tmp_path / "output" / "ERR"
        err.mkdir(parents=True, exist_ok=True)
        if scenario == "stale_error":
            (err / "old.txt").write_text("previous run")
        env = dict(
            os.environ,
            PYTHON=sys.executable,
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=str(tmp_path),
            PROTENIX_GEMS_MODE=mode,
            SCENARIO=scenario,
            TEST_VENDOR=vendor,
            ROUTE="native",
        )
        if sdk:
            env["PPU_SDK"] = "/test"
        else:
            env.pop("PPU_SDK", None)
        result = subprocess.run(
            ["bash", str(script), "pred", "-i", "sample.json", *options],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert (tmp_path / "restored").read_text() == "True", result.stderr
        return result

    return run


@pytest.mark.parametrize(
    "scenario,ok",
    [
        ("valid", True),
        ("legacy", True),
        ("stale_error", True),
        ("batch_success", True),
        ("no_prediction", False),
        ("exception", False),
        ("partial", False),
        ("coordinate_nan", False),
        ("bad_shape", False),
        ("confidence_inf", False),
        ("dump_error", False),
        ("batch_preprocess", False),
        ("batch_read", False),
        ("batch_empty", False),
        ("batch_dump", False),
    ],
)
def test_fp16_exit_status(run_cli, scenario, ok):
    result = run_cli("-d", "fp16", scenario=scenario)
    assert (result.returncode == 0) == ok, result.stderr
    assert json.loads(result.stdout) == ["native", "fp16", False, "torch", "torch"]
    if not ok:
        assert "FP16 prediction failed" in result.stderr


@pytest.mark.parametrize(
    "mode,vendor,options,expected",
    [
        ("auto", "thead", "-d fp16", ("fp16", "fp16", False, "torch", "torch")),
        ("fused", "thead", "-d fp16", ("fused", "fp16", False, "torch", "torch")),
        ("full", "thead", "--dtype=fp16", ("full", "fp16", False, "torch", "torch")),
        (
            "reference",
            "thead",
            "-d fp16",
            ("reference", "fp16", False, "torch", "torch"),
        ),
        (
            "full",
            "thead",
            "-d fp16 --enable_tf32=yes --trimul_kernel=cuequivariance --triatt_kernel triattention",
            ("full", "fp16", True, "cuequivariance", "triattention"),
        ),
        (
            "auto",
            "thead",
            "--dtype fp16 --enable_tf32 true --triatt_kernel cuequivariance",
            ("fp16", "fp16", True, "torch", "cuequivariance"),
        ),
        (
            "auto",
            "nvidia",
            "-d fp16",
            ("full", "fp16", True, "cuequivariance", "cuequivariance"),
        ),
        (
            "auto",
            "thead",
            "",
            ("full", "bf16", True, "cuequivariance", "cuequivariance"),
        ),
        (
            "auto",
            "thead",
            "--dtype=fp32",
            ("full", "fp32", True, "cuequivariance", "cuequivariance"),
        ),
        (
            "auto",
            "thead",
            "-d fp32 --enable_tf32 false",
            ("fp32", "fp32", False, "torch", "torch"),
        ),
        (
            "full",
            "thead",
            "-d fp32 --enable_tf32=0",
            ("full", "fp32", False, "cuequivariance", "cuequivariance"),
        ),
    ],
)
def test_cli_precision_options(run_cli, mode, vendor, options, expected):
    result = run_cli(*options.split(), mode=mode, vendor=vendor)
    assert result.returncode == 0, result.stderr
    assert tuple(json.loads(result.stdout)) == expected


@pytest.mark.parametrize(
    "mode,options,expected",
    [
        ("auto", "-d fp16", "direct"),
        ("auto", "--dtype=fp16", "direct"),
        ("fused", "--dtype=fp16", "direct-fused"),
        ("auto", "-d fp32 --enable_tf32 false", "fp32"),
        ("auto", "--dtype fp32 --enable_tf32 true", "full"),
        ("auto", "-d bf16", "full"),
        ("native", "-d fp16", "native"),
        ("reference", "-d fp16", "reference"),
        ("full", "-d fp16", "full"),
    ],
)
def test_ppu_sdk_imports(run_cli, mode, options, expected):
    scoped = expected in ("native", "reference", "direct", "direct-fused")
    scenario = "scoped" if scoped else "valid"
    result = run_cli(*options.split(), mode=mode, sdk=True, scenario=scenario)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)[0] == expected


def test_scoped_explicit_options(run_cli):
    result = run_cli(
        "--dtype=fp16",
        "--enable_tf32=yes",
        "--trimul_kernel=cuequivariance",
        "--triatt_kernel",
        "triattention",
        sdk=True,
        mode="auto",
        scenario="scoped",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [
        "direct",
        "fp16",
        True,
        "cuequivariance",
        "triattention",
    ]


@pytest.mark.parametrize(
    "options,expected",
    [
        ("-d fp16", "fp16"),
        ("-d fp32 --enable_tf32=0", "fp32"),
        ("-d fp32", "full"),
    ],
)
def test_existing_package_import(run_cli, options, expected):
    result = run_cli(*options.split(), mode="auto", sdk=True, scenario="preimport")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)[0] == expected


@pytest.mark.parametrize("dtype,sdk", [("fp32", False), ("bf16", True)])
def test_fused_requires_fp16(run_cli, dtype, sdk):
    result = run_cli("-d", dtype, mode="fused", sdk=sdk)
    assert result.returncode != 0
    assert "PROTENIX_GEMS_MODE=fused requires --dtype fp16" in result.stderr


@pytest.mark.parametrize("scenario,sdk", [("valid", False), ("preimport", True)])
def test_fused_requires_ppu(run_cli, scenario, sdk):
    result = run_cli(
        "-d", "fp16", mode="fused", vendor="nvidia", scenario=scenario, sdk=sdk
    )
    assert result.returncode != 0
    assert "PROTENIX_GEMS_MODE=fused requires a T-Head PPU" in result.stderr


@pytest.mark.parametrize("sdk", [False, True])
def test_fused_rejects_nonfinite_predictions(run_cli, sdk):
    result = run_cli("-d", "fp16", mode="fused", sdk=sdk, scenario="coordinate_nan")
    assert result.returncode != 0
    assert "FP16 prediction failed" in result.stderr
