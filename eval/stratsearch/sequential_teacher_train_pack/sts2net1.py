"""Read and write the official STS2NET1 weight file defined by train/sts2ai/export.py.

This is the inverse of export.write_model / PolicyNet's C# loader. It does not invent
a new format. Training code may wrap the tensors in a torch state_dict later.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"STS2NET1"
CONFIG_FIELDS = (
    "vocab_size", "d_model", "n_layers", "n_heads", "d_ff", "n_memory",
    "recurrent", "dropout", "moe_layers", "expert_ids",
)


def read_sts2net1(path: Path) -> dict:
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"{path} is not an STS2NET1 file")
        (jlen,) = struct.unpack("<i", f.read(4))
        if jlen < 2 or jlen > 16_000_000:
            raise ValueError("implausible STS2NET1 metadata length")
        meta = json.loads(f.read(jlen))
        blob = f.read()
    if not isinstance(meta, dict) or "config" not in meta or "tensors" not in meta:
        raise ValueError("STS2NET1 metadata missing config/tensors")
    tensors = {}
    for item in meta["tensors"]:
        name, shape, offset = item["name"], list(item["shape"]), int(item["offset"])
        n = int(np.prod(shape)) if shape else 1
        start = offset * 4
        end = start + n * 4
        if start < 0 or end > len(blob):
            raise ValueError(f"tensor {name} overruns file")
        arr = np.frombuffer(blob, dtype="<f4", count=n, offset=start).copy().reshape(shape)
        tensors[name] = arr
    cfg = {k: meta["config"][k] for k in CONFIG_FIELDS if k in meta["config"]}
    if "expert_ids" in cfg and isinstance(cfg["expert_ids"], list):
        cfg["expert_ids"] = tuple(cfg["expert_ids"])
    return {
        "path": str(path),
        "config": cfg,
        "encode_allies": bool(meta.get("encode_allies", False)),
        "tensors": tensors,
        "meta": meta,
    }


def write_sts2net1(path: Path, config: dict, tensors: dict[str, np.ndarray], encode_allies: bool = False) -> None:
    path = Path(path)
    items, blobs, off = [], [], 0
    for name, arr in tensors.items():
        a = np.asarray(arr, dtype="<f4")
        items.append({"name": name, "shape": list(a.shape), "offset": off})
        blobs.append(a.tobytes())
        off += a.size
    meta = json.dumps({"config": config, "tensors": items, "encode_allies": bool(encode_allies)}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<i", len(meta)))
        f.write(meta)
        for blob in blobs:
            f.write(blob)
    tmp.replace(path)
