"""Decode teacher PUBLIC observations into the student tensor layout in train/sts2ai/spec.py.

Allowed keys are the verified STUDENT_FEATURE_CONTRACT allowlist. Layouts follow
ObsSpec / PolicyNet.Forward / export.read_obs: tok_cat [T,5], tok_num [T,32],
act_cat [A,3], act_ref [A,2], act_num [A,8]. Integer fields may be flat or nested;
float fields are little-endian float32 base64, as in the contract key names.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

CONTRACT_KEYS = (
    "num_tokens",
    "num_actions",
    "tok_cat",
    "tok_num_f32_le_b64",
    "act_cat",
    "act_ref",
    "act_num_f32_le_b64",
)
OPTIONAL_KEYS = frozenset({"row_id"})
N_TOK_CAT, F_TOK, N_ACT_CAT, F_ACT = 5, 32, 3, 8


def load_contract(path: Path) -> list[str]:
    data = json.loads(Path(path).read_text())
    keys = data.get("allowed_model_input_keys")
    if list(keys) != list(CONTRACT_KEYS):
        raise ValueError(f"STUDENT_FEATURE_CONTRACT.json keys mismatch: {keys}")
    return list(keys)


def _int_array(value, rows: int, width: int, name: str) -> np.ndarray:
    if not isinstance(value, list) or rows < 1 or width < 1:
        raise ValueError(f"{name} missing or empty")
    if value and isinstance(value[0], list):
        if len(value) != rows or any(len(row) != width for row in value):
            raise ValueError(f"{name} expected nested shape [{rows},{width}]")
        arr = np.asarray(value, dtype=np.int32)
    else:
        if len(value) != rows * width:
            raise ValueError(f"{name} expected flat length {rows * width}")
        arr = np.asarray(value, dtype=np.int32).reshape(rows, width)
    if arr.shape != (rows, width):
        raise ValueError(f"{name} shape {arr.shape}")
    return arr


def _f32_b64(value, rows: int, width: int, name: str) -> np.ndarray:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be non-empty base64")
    raw = base64.b64decode(value, validate=True)
    arr = np.frombuffer(raw, dtype="<f4")
    if arr.size != rows * width:
        raise ValueError(f"{name} decoded {arr.size} floats, expected {rows * width}")
    return np.array(arr, dtype=np.float32, copy=True).reshape(rows, width)


def decode_observation(obj: dict, allowed: tuple[str, ...] = CONTRACT_KEYS) -> dict:
    if not isinstance(obj, dict):
        raise ValueError("observation must be an object")
    extra = set(obj) - set(allowed) - OPTIONAL_KEYS
    missing = set(allowed) - set(obj)
    if extra or missing:
        raise ValueError(f"observation keys extra={sorted(extra)} missing={sorted(missing)}")
    nt, na = int(obj["num_tokens"]), int(obj["num_actions"])
    if nt < 1 or na < 1:
        raise ValueError("num_tokens and num_actions must be positive")
    return {
        "num_tokens": nt,
        "num_actions": na,
        "row_id": obj.get("row_id"),
        "tok_cat": _int_array(obj["tok_cat"], nt, N_TOK_CAT, "tok_cat"),
        "tok_num": _f32_b64(obj["tok_num_f32_le_b64"], nt, F_TOK, "tok_num_f32_le_b64"),
        "act_cat": _int_array(obj["act_cat"], na, N_ACT_CAT, "act_cat"),
        "act_ref": _int_array(obj["act_ref"], na, 2, "act_ref"),
        "act_num": _f32_b64(obj["act_num_f32_le_b64"], na, F_ACT, "act_num_f32_le_b64"),
    }


def load_observation(path: Path, allowed: tuple[str, ...] = CONTRACT_KEYS) -> dict:
    return decode_observation(json.loads(Path(path).read_text()), allowed)
