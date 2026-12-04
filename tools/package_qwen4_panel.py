#!/usr/bin/env python3
"""Extend the QEngine 1.5.1 Linux CUDA 13 text bundle with Qwen4 for SM75."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.base.resolve():
        parser.error("base and output archives must be different files")

    tools = ("convert_flash_next.py", "convert_qwen4_35b.py", "prepare_qwen4_tokenizer.py")
    additions = {f"tools/{name}": ROOT / "tools" / name for name in tools}
    additions.update({
        path.relative_to(ROOT).as_posix(): path
        for path in (ROOT / "server").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    })
    additions["sm75/libqflash_qwen4.so"] = args.library
    with args.library.open("rb") as stream:
        library_hash = file_digest(stream, "sha256").hexdigest()

    with tempfile.NamedTemporaryFile(dir=args.output.parent, prefix=".qengine-qwen4-", delete=False) as stage:
        staging_path = Path(stage.name)
    try:
        with ZipFile(args.base) as base, ZipFile(staging_path, "w", ZIP_DEFLATED, compresslevel=5) as target:
            manifest = json.loads(base.read("manifest.json"))
            if manifest.get("upstream") != "v1.5.1" or manifest.get("variant") != "text":
                raise ValueError("the base must be the QEngine 1.5.1 text bundle")
            for entry in base.infolist():
                if entry.filename.startswith("server/") or entry.filename in additions or entry.filename == "manifest.json":
                    continue
                member = ZipInfo(entry.filename, entry.date_time)
                member.external_attr = entry.external_attr
                member.compress_type = ZIP_DEFLATED
                with base.open(entry) as source, target.open(member, "w") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
            for name, path in sorted(additions.items()):
                target.write(path, name)
            manifest["qwen4"] = {"architecture": 75, "mode": "text", "library_sha256": library_hash}
            target.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        with ZipFile(staging_path) as bundle:
            if bundle.testzip() is not None or len(bundle.infolist()) > 20000 or sum(
                member.file_size for member in bundle.infolist()
            ) > 1 << 30:
                raise ValueError("bundle does not meet the panel's runtime archive limits")
        staging_path.replace(args.output)
    finally:
        staging_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
