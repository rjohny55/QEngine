#!/usr/bin/env python3
"""Prepare Qwen4-35B-A3B W4A16-FP8PLE for the experimental QEngine text library."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np
from safetensors.torch import save_file
import torch

from convert_flash_next import Src, header, rtn_int4
from prepare_qwen4_tokenizer import prepare


MODEL_PREFIX = "model.language_model."
PLE_PREFIX = MODEL_PREFIX + "layers.1.ple.ple_embedding."
LAYERS, EXPERTS, HIDDEN, INTERMEDIATE = 40, 256, 2048, 512
NGRAM_ROWS, NGRAM_WIDTH, NGRAM_SHARDS = 1250028, 128, 128


def requantize(packed, scales, rows, columns):
    """Convert the source's unsigned-offset INT4 groups of 32 to engine groups of 128."""
    if packed.dtype != torch.int32 or tuple(packed.shape) != (rows, columns // 8):
        raise ValueError(f"unexpected expert packed shape or dtype {packed.shape} {packed.dtype}")
    if scales.dtype != torch.bfloat16 or tuple(scales.shape) != (rows, columns // 32):
        raise ValueError(f"unexpected expert scale shape or dtype {scales.shape} {scales.dtype}")
    source = packed.numpy().view(np.uint32)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    values = (((source[..., None] >> shifts) & 15).reshape(rows, -1, 32).astype(np.float32) - 8)
    values *= scales.float().numpy()[..., None]
    groups = values.reshape(rows, -1, 128)
    max_value = np.abs(groups).max(-1, keepdims=True).clip(min=1e-12)
    error = np.full(max_value.shape, np.inf, dtype=np.float32)
    best_scale = np.empty(max_value.shape, dtype=np.float16)
    for clip in (1.0, 0.9, 0.8):
        scale = np.maximum(max_value * (clip / 7), np.finfo(np.float16).smallest_subnormal).astype(np.float16)
        quant = np.rint(groups / scale).clip(-8, 7)
        residual = ((quant * scale - groups) ** 2).sum(-1, keepdims=True)
        better = residual < error
        error = np.where(better, residual, error)
        best_scale = np.where(better, scale, best_scale)
    quant = (np.rint(groups / best_scale).clip(-8, 7) + 8).astype(np.uint32).reshape(rows, -1, 8)
    packed = np.bitwise_or.reduce(quant << shifts, axis=-1).view(np.int32)
    relative = math.sqrt(float(error.sum()) / max(float((groups * groups).sum()), 1e-30))
    return torch.from_numpy(packed), torch.from_numpy(best_scale.reshape(rows, -1)), relative


def convert_layer(job):
    torch.set_num_threads(1)
    source, destination, layer = job
    src = Src(source)
    mtp = layer == LAYERS
    prefix = "mtp.layers.0." if mtp else f"{MODEL_PREFIX}layers.{layer}."
    out = {}
    routed = prefix + "mlp.experts."
    gu = torch.empty((EXPERTS, 2 * INTERMEDIATE, HIDDEN // 8), dtype=torch.int32)
    gs = torch.empty((EXPERTS, 2 * INTERMEDIATE, HIDDEN // 128), dtype=torch.float16)
    dn = torch.empty((EXPERTS, HIDDEN, INTERMEDIATE // 8), dtype=torch.int32)
    ds = torch.empty((EXPERTS, HIDDEN, INTERMEDIATE // 128), dtype=torch.float16)
    loss = []
    for expert in range(EXPERTS):
        ep = f"{routed}{expert}."
        for name, rows, cols, qdest, sdest in (
            ("gate_proj", INTERMEDIATE, HIDDEN, gu[expert, :INTERMEDIATE], gs[expert, :INTERMEDIATE]),
            ("up_proj", INTERMEDIATE, HIDDEN, gu[expert, INTERMEDIATE:], gs[expert, INTERMEDIATE:]),
            ("down_proj", HIDDEN, INTERMEDIATE, dn[expert], ds[expert]),
        ):
            base = ep + name
            packed, scales, delta = requantize(
                src.get(base + ".weight_packed"), src.get(base + ".weight_scale"), rows, cols
            )
            qdest.copy_(packed)
            sdest.copy_(scales)
            loss.append(delta)
    for name, tensor in (("gate_up_proj.weight_packed", gu), ("gate_up_proj.weight_scale", gs),
                         ("down_proj.weight_packed", dn), ("down_proj.weight_scale", ds)):
        out[routed + name] = tensor
    shared = prefix + "mlp.shared_expert."
    gq, sg, _ = rtn_int4(src.get(shared + "gate_proj.weight"), torch.float16)
    uq, su, _ = rtn_int4(src.get(shared + "up_proj.weight"), torch.float16)
    dq, sd, _ = rtn_int4(src.get(shared + "down_proj.weight"), torch.float16)
    out[shared + "gate_up_proj.weight_packed"] = torch.cat((gq, uq))
    out[shared + "gate_up_proj.weight_scale"] = torch.cat((sg, su))
    out[shared + "down_proj.weight_packed"] = dq
    out[shared + "down_proj.weight_scale"] = sd
    if layer == 1:
        for name in ("ple.key_proj", "ple.value_proj"):
            base = prefix + name
            packed, scales, _ = rtn_int4(src.get(base + ".weight"), torch.bfloat16)
            out[base + ".weight_packed"] = packed
            out[base + ".weight_scale"] = scales
    if mtp:
        for name in src.keys("mtp."):
            if not name.startswith(routed):
                out[name] = src.get(name).contiguous()
    filename = "mtp.safetensors" if mtp else f"qengine-layer-{layer:02}.safetensors"
    save_file(out, str(Path(destination) / filename))
    return {"layer": layer, "mean_relative_rms": sum(loss) / len(loss), "max_relative_rms": max(loss)}


def copy_ngrams(src, path):
    dtype = "F8_E4M3"
    scale = src.get(PLE_PREFIX + "ngram_embedding.weight_scale")
    if scale.numel() != 1 or not math.isfinite(float(scale.item())) or scale.item() <= 0:
        raise ValueError("the PLE table must have one positive finite scale")
    table_header = {PLE_PREFIX + "ngram_fp8_scale": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    nbytes = NGRAM_ROWS * NGRAM_WIDTH
    locations = []
    file_headers = {}
    for shard in range(NGRAM_SHARDS):
        name = f"{PLE_PREFIX}ngram_embedding.shard_{shard}.weight"
        origin = src.where[name]
        if origin not in file_headers:
            with open(origin, "rb") as stream:
                file_headers[origin] = struct.unpack("<Q", stream.read(8))[0] + 8, header(origin)
        start, tensors = file_headers[origin]
        entry = tensors[name]
        begin, end = entry["data_offsets"]
        if entry["dtype"] != dtype or entry["shape"] != [NGRAM_ROWS, NGRAM_WIDTH] or end - begin != nbytes:
            raise ValueError(f"unexpected PLE format for {name}: {entry}")
        locations.append((origin, start + begin))
        offset = 4 + shard * nbytes
        table_header[f"{PLE_PREFIX}ngram_q8.shard_{shard}"] = {
            "dtype": "U8", "shape": [NGRAM_ROWS, NGRAM_WIDTH], "data_offsets": [offset, offset + nbytes],
        }
    encoded = json.dumps(table_header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as target:
        target.write(struct.pack("<Q", len(encoded)))
        target.write(encoded)
        target.write(struct.pack("<f", float(scale.item())))
        for origin, offset in locations:
            with open(origin, "rb") as stream:
                stream.seek(offset)
                remaining = nbytes
                while remaining:
                    data = stream.read(min(remaining, 8 * 1024 * 1024))
                    if not data:
                        raise ValueError(f"truncated PLE shard in {origin}")
                    target.write(data)
                    remaining -= len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.destination.absolute()
    if destination.exists() or destination.is_symlink() or args.workers < 1:
        parser.error("destination must be a new path and workers must be positive")
    config = json.loads((source / "config.json").read_text())
    shape = config["text_config"]
    expected = {"model_type": "qwen4_moe_text", "hidden_size": HIDDEN, "num_hidden_layers": LAYERS,
                "num_experts": EXPERTS, "moe_intermediate_size": INTERMEDIATE, "num_attention_heads": 16,
                "linear_num_value_heads": 32, "ple_embedding_dtype": "float8_e4m3fn"}
    if any(shape.get(key) != value for key, value in expected.items()):
        raise ValueError("source geometry does not match the Qwen4-35B-A3B engine")
    spec = config["quantization_config"]
    group = spec["config_groups"]["group_0"]["weights"]
    if spec["quant_method"] != "compressed-tensors" or not group["symmetric"] or (
        group["num_bits"], group["group_size"]
    ) != (4, 32):
        raise ValueError("source must contain symmetric compressed-tensors INT4 groups of 32")

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=destination.name + ".partial-", dir=destination.parent))
    try:
        for origin in source.iterdir():
            if origin.suffix == ".safetensors":
                (stage / origin.name).symlink_to(origin)
            elif origin.suffix in (".json", ".jinja", ".txt") and origin.name != "config.json":
                shutil.copyfile(origin, stage / origin.name)
        config["qengine_checkpoint"] = "qwen4-35b-a3b-w4a16-fp8ple-qengine-g128"
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        prepare(source, stage)
        src = Src(str(source))
        copy_ngrams(src, stage / "qengine-ngram-fp8.safetensors")
        print("FP8 PLE table copied without requantization", flush=True)
        records = []
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
            for record in pool.map(convert_layer, ((str(source), str(stage), layer) for layer in range(LAYERS + 1))):
                print(json.dumps(record), flush=True)
                records.append(record)
        (stage / "qengine-conversion.json").write_text(json.dumps(records, indent=2) + "\n")
        stage.rename(destination)
    except BaseException:
        print(f"Incomplete conversion was kept at {stage}", flush=True)
        raise


if __name__ == "__main__":
    main()
