"""Generate the tested Qwen4 Russian draft ordering without modifying the model."""
import hashlib
import re
import sys
import tempfile
from array import array
from pathlib import Path

TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
STOCK = "3aef8e8598e107d323a089afa6acd61dfc3921b72d4dbd42103751d858480885"
RU = "7f397e7a7f0df9766fda844f88d9fc79c167eaff80b8ee403d427a0530fddffe"


def reorder(ids, ru):
    head = ids[:32768]
    rest = ids[32768:]
    for take in (True, False):
        head.extend(i for i in rest if (i in ru) == take)
    if not ru.issubset(head[:65536]):
        raise ValueError("Russian tokens do not fit the draft head")
    return head


def ranking(model):
    from tokenizers import Tokenizer
    tok = model / "tokenizer.json"
    original = model / "token_rank.bin"
    if original.stat().st_size != 248077 * 4:
        raise ValueError("different ranking size")
    raw = original.read_bytes()
    if hashlib.sha256(raw).hexdigest() != STOCK or hashlib.sha256(tok.read_bytes()).hexdigest() != TOKENIZER:
        raise ValueError("unrecognized tokenizer or draft ranking")
    ids = array("i")
    ids.frombytes(raw)
    if sys.byteorder != "little" or ids.itemsize != 4:
        raise ValueError("expected little-endian 32-bit integers")
    tokenizer = Tokenizer.from_file(str(tok))
    letters = re.compile("[А-Яа-яЁё]")
    ru = {i for i in ids if letters.search(tokenizer.decode([i]))}
    data = reorder(ids, ru).tobytes()
    if hashlib.sha256(data).hexdigest() != RU:
        raise ValueError("unexpected draft ranking hash")
    return data


def prepare(model, mode):
    mode = mode.strip().lower() or "auto"
    if mode == "stock":
        return None
    if mode not in ("auto", "ru"):
        raise ValueError("NEITH_QWEN4_VOCAB must be auto, stock or ru")
    try:
        data = ranking(Path(model))
        folder = tempfile.TemporaryDirectory(prefix="q35-rank-")
        path = Path(folder.name) / "token_rank.bin"
        path.write_bytes(data)
        return folder
    except (OSError, ValueError) as err:
        if mode == "ru":
            raise
        print(f"[neith] stock draft vocabulary ({err})", flush=True)
        return None
