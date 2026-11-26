#!/usr/bin/env python3
"""Convert a released STS2NET1 .bin (already EMA) into a weights-only .pt for --init-mode weights."""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from dataclasses import asdict, fields
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from sts2ai.model import ModelConfig, Sts2Net
from sts2ai.export import write_model


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_bin(path: Path):
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"STS2NET1":
            raise SystemExit(f"bad magic {magic!r} in {path}")
        (meta_len,) = struct.unpack("<i", f.read(4))
        meta = json.loads(f.read(meta_len))
        blob = f.read()
    state = {}
    for t in meta["tensors"]:
        n = 1
        for s in t["shape"]:
            n *= s
        start = t["offset"] * 4
        raw = blob[start:start + n * 4]
        if len(raw) != n * 4:
            raise SystemExit(f"short tensor {t['name']}: got {len(raw)}, want {n * 4}")
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone().reshape(t["shape"])
        state[t["name"]] = tensor
    return meta, state


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/shi/project/sts2ai/weights/ironclad.bin")
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else "/home/shi/project/sts2ai/weights/ironclad_released_ema.pt")
    meta, state = read_bin(src)
    allowed = {f.name for f in fields(ModelConfig)}
    raw_cfg = meta["config"]
    extra = set(raw_cfg) - allowed
    missing_keys = allowed - set(raw_cfg)
    if extra:
        print("config extra keys (ignored):", sorted(extra))
    if missing_keys:
        print("config missing keys (defaults):", sorted(missing_keys))
    cfg = ModelConfig(**{k: v for k, v in raw_cfg.items() if k in allowed})
    # JSON may turn tuples into lists
    if isinstance(cfg.expert_ids, list):
        cfg = ModelConfig(**{**asdict(cfg), "expert_ids": tuple(cfg.expert_ids)})
    model = Sts2Net(cfg)
    model.load_state_dict(state, strict=True)
    nparams = sum(p.numel() for p in model.parameters())
    print("tensors", len(state), "params", nparams, "config", asdict(cfg))
    print("encode_allies", meta.get("encode_allies"))

    tmp = Path("/tmp/sts2ai-hi/ironclad_roundtrip.bin")
    write_model(model, str(tmp), encode_allies=bool(meta.get("encode_allies")))
    meta2, state2 = read_bin(tmp)
    assert set(state2) == set(state)
    for k in state:
        if not torch.equal(state[k], state2[k]):
            raise SystemExit(f"round-trip mismatch on {k}")
    print("round-trip tensors identical")

    ck = {
        "model": {k: v.clone() for k, v in state.items()},
        "ema": {k: v.clone() for k, v in state.items()},
        "mcfg": asdict(cfg),
        "inference_metadata": {"encode_allies": bool(meta.get("encode_allies", False))},
        "weights_only_import": True,
        "source_bin": str(src),
        "source_bin_sha256": sha256(src),
        "note": "Converted from official released ironclad.bin (EMA) for --init-mode weights.",
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, dst)
    print("wrote", dst, "bytes", dst.stat().st_size, "sha256", sha256(dst))

    ck2 = torch.load(dst, map_location="cpu", weights_only=False)
    m2 = Sts2Net(ModelConfig(**{**ck2["mcfg"], "expert_ids": tuple(ck2["mcfg"].get("expert_ids") or ())}))
    m2.load_state_dict(ck2["model"], strict=True)
    for k, v in state.items():
        assert torch.equal(v, ck2["model"][k]), k
        assert torch.equal(v, ck2["ema"][k]), k
    print("pt reload ok")


if __name__ == "__main__":
    main()
