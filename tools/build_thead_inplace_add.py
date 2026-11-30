"""Build the contiguous FP32/BF16 in-place add kernel with the active T-Head SDK."""

import argparse
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "src/flag_gems/runtime/backend/_thead/ops",
    )
    args = parser.parse_args()
    os.environ.setdefault("MAX_JOBS", "2")
    from torch.utils.cpp_extension import load

    src = root / "cpp/csrc/thead_inplace_add"
    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    module = load(
        name="_thead_inplace_add",
        sources=[str(src / "registration.cpp"), str(src / "inplace_add.cu")],
        build_directory=str(build),
        with_cuda=True,
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O3"],
        verbose=True,
    )
    binary = Path(module.__file__).resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / binary.name
    if binary != destination:
        with NamedTemporaryFile(dir=output, delete=False) as staged:
            temporary = Path(staged.name)
        try:
            shutil.copy2(binary, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    print(destination)


if __name__ == "__main__":
    main()
