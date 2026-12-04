#!/usr/bin/env python3
"""Export the Qwen4 byte-pair tokenizer for QEngine's local tokenizers runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from tiktoken import Encoding
from tiktoken.load import load_tiktoken_bpe
from transformers.convert_slow_tokenizer import TikTokenConverter


PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def prepare(source, destination):
    vocabulary = source / "tiktoken.model"
    ranks = load_tiktoken_bpe(str(vocabulary))
    config = json.loads((source / "tokenizer_config.json").read_text())
    tokens = config["added_tokens_decoder"]
    specials = {tokens.get(str(i), {}).get("content", f"<|reserved_token_{i}|>"): i
                for i in range(len(ranks), 248320)}
    if len(ranks) != 248044 or len(specials) != 276:
        raise ValueError("unexpected Qwen4 vocabulary layout")
    fast = TikTokenConverter(
        vocab_file=str(vocabulary), pattern=PATTERN, extra_special_tokens=list(specials),
    ).converted()
    if any(fast.token_to_id(text) != index for text, index in specials.items()):
        raise ValueError("converted special-token IDs differ from the checkpoint")
    ref = Encoding(name="qwen4-reference", pat_str=PATTERN, mergeable_ranks=ranks, special_tokens=specials)
    samples = ("What is 17 times 19?\n", "доброе утро", "中文 0123", "<|im_start|>assistant\n<think></think>")
    for text in samples:
        if fast.encode(text).ids != ref.encode(text, allowed_special="all"):
            raise ValueError(f"converted tokenization differs on {text!r}")
    path = destination / "tokenizer.json.tmp"
    fast.save(str(path))
    path.replace(destination / "tokenizer.json")
    renderer = source / "encoding_qwen4.py"
    shutil.copyfile(renderer, destination / renderer.name)
    (destination / "qengine-chat-renderer.sha256").write_text(hashlib.sha256(renderer.read_bytes()).hexdigest() + "\n")
    print("Qwen4 tokenizer matched the checkpoint, including all 276 special token IDs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.destination)
