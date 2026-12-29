"""Build SkeAI's optional Rust numerical core."""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SkeAI Rust core.")
    parser.add_argument("--opencl", action="store_true", help="Enable the OpenCL feature.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cargo = shutil.which("cargo")
    if cargo is None:
        raise RuntimeError("Cargo was not found. Install Rust and add Cargo to PATH.")

    command = [
        cargo,
        "build",
        "--release",
        "--manifest-path",
        str(root / "rust" / "skeai-core" / "Cargo.toml"),
    ]
    if args.opencl:
        command.extend(["--features", "opencl"])

    print("Building SkeAI Rust core:", flush=True)
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
