#!/usr/bin/env python3
"""Open a NeithOS 1.6.2 CMP50 text checkpoint with its bundled compatibility runtime."""
import os
from pathlib import Path
import sys


def main():
    package = Path(__file__).resolve().parents[1]
    legacy = package / "legacy-qwen4" / "server" / "qwen4_panel.py"
    if not legacy.is_file():
        sys.exit("Install the NeithOS release bundle for legacy CMP50 Qwen4 checkpoints.")
    os.execv(sys.executable, [sys.executable, str(legacy), *sys.argv[1:]])


if __name__ == "__main__":
    main()
