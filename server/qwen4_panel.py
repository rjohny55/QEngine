#!/usr/bin/env python3
"""Prepare Qwen4 weights once, then replace this process with the API server."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
FORMAT = "qwen4-35b-a3b-w4a16-fp8ple-qengine-g128"


def prepared_model(source, root):
    source = source.resolve(strict=True)
    if not source.is_dir():
        raise ValueError(f"Qwen4 checkpoint is not a directory: {source}")
    fields = json.loads((source / "config.json").read_text())
    if fields.get("qengine_checkpoint") == FORMAT:
        return source
    files = sorted(source.glob("*.safetensors"))
    for name in ("config.json", "tiktoken.model", "tokenizer_config.json", "encoding_qwen4.py"):
        files.append(source / name)
    fingerprint = sha256(f"{FORMAT}\0{source}".encode())
    for file in files:
        info = file.stat()
        fingerprint.update(f"\0{file.name}\0{info.st_size}\0{info.st_mtime_ns}".encode())
    name = fingerprint.hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / name
    with (root / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (destination / "qengine-conversion.json").is_file():
            return destination
        print("Preparing the Qwen4 checkpoint for QEngine (first launch)", flush=True)
        with tempfile.TemporaryDirectory(prefix=f".{name[:12]}-", dir=root) as stage:
            output = Path(stage) / "prepared"
            command = [
                sys.executable, str(ROOT / "tools/convert_qwen4_35b.py"),
                "--source", str(source), "--destination", str(output),
            ]
            # The converter uses the panel's Torch/Transformers installation.
            # The bundled tokenizer on PYTHONPATH belongs to the API server.
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            env.pop("PYTHONPATH", None)
            subprocess.run(command, env=env, check=True)
            output.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--panel-prepared-root", type=Path, required=True)
    args, server_flags = parser.parse_known_args()
    model = prepared_model(args.model, args.panel_prepared_root)
    server = ROOT / "server/app.py"
    os.execv(sys.executable, [sys.executable, str(server), "--model", str(model), *server_flags])


if __name__ == "__main__":
    main()
