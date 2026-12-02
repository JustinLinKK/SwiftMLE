"""CPU-only training-loader length check, intended for an isolated Docker process."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path

from .v511_loader_contract import extract_loader_contract
from ..prediction.source_contract import disable_network, import_source_module


def inspect_loader(source: Path, expected_sha256: str) -> dict:
    if source.is_symlink():
        raise ValueError("loader source cannot be a symbolic link")
    source = source.resolve(strict=True)
    if source.suffix != ".py" or source.stat().st_size > 1024 * 1024:
        raise ValueError("loader source must be a small regular Python file")
    source_bytes = source.read_bytes()
    actual_sha256 = sha256(source_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError("source changed before CPU loader probe")
    contract = extract_loader_contract(source_bytes.decode("utf-8"))
    if contract is None or contract.source_sha256 != actual_sha256:
        raise ValueError("no source-matched fixed loader contract")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"-1", ""}:
        raise ValueError("CPU probe must hide the GPU")
    disable_network()
    with open(os.devnull, "w") as discard, redirect_stdout(discard):
        module = import_source_module(source, entry="CandidateAdapter")
        adapter = module.CandidateAdapter()
        loader = adapter.build_training_loader()
        steps = len(loader)
    if type(steps) is not int or not 1 <= steps <= 100000:
        raise ValueError("training loader has no bounded positive length")
    if sha256(source.read_bytes()).hexdigest() != actual_sha256:
        raise ValueError("source changed during CPU loader probe")
    return {
        "schema": "v511_cpu_loader_length_v1",
        "source_sha256": actual_sha256,
        "steps_per_epoch": steps,
        "loader_name": contract.loader_name,
        "loader_line": contract.loader_line,
        "steps_line": contract.steps_line,
        "adapter_method_line": contract.adapter_method_line,
        "gpu_visible": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    args = parser.parse_args()
    result = inspect_loader(args.source, args.source_sha256)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
