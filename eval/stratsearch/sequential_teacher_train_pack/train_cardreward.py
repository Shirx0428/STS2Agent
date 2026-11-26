"""Supervised CardReward update from official STS2NET1 weights.

The official net is frozen and used only as a KL teacher and initializer.
The student sees only contract public tensors. Combat decisions are not in
this dataset; a same-state KL term limits how far CardReward logits can move.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from sts2net1 import read_sts2net1, write_sts2net1


def _require_torch():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError("training needs the repo's CUDA PyTorch (train/requirements.txt)") from exc
    return torch, F


def _model_from_bin(torch, bin_path: Path):
    from sts2ai.export import write_model
    from sts2ai.model import ModelConfig, Sts2Net

    packed = read_sts2net1(bin_path)
    cfg = ModelConfig(**packed["config"])
    if cfg.moe_layers:
        raise RuntimeError("official Ironclad play weights must be a dense STS2NET1, not a MoE file")
    model = Sts2Net(cfg)
    state = {name: torch.from_numpy(arr) for name, arr in packed["tensors"].items()}
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"official bin does not match Sts2Net: missing={missing} unexpected={unexpected}")
    return model, packed, write_model


def _collate(torch, examples, index):
    batch = [examples[i] for i in index]
    t = max(ex["obs"]["num_tokens"] for ex in batch)
    a = max(ex["obs"]["num_actions"] for ex in batch)
    tok_cat = torch.zeros(len(batch), t, 5, dtype=torch.long)
    tok_num = torch.zeros(len(batch), t, 32, dtype=torch.float32)
    act_cat = torch.zeros(len(batch), a, 3, dtype=torch.long)
    act_ref = torch.full((len(batch), a, 2), -1, dtype=torch.long)
    act_num = torch.zeros(len(batch), a, 8, dtype=torch.float32)
    target = torch.zeros(len(batch), dtype=torch.long)
    for i, ex in enumerate(batch):
        obs = ex["obs"]
        nt, na = obs["num_tokens"], obs["num_actions"]
        tok_cat[i, :nt] = torch.from_numpy(np.asarray(obs["tok_cat"], dtype=np.int32))
        tok_num[i, :nt] = torch.from_numpy(np.asarray(obs["tok_num"], dtype=np.float32))
        act_cat[i, :na] = torch.from_numpy(np.asarray(obs["act_cat"], dtype=np.int32))
        act_ref[i, :na] = torch.from_numpy(np.asarray(obs["act_ref"], dtype=np.int32))
        act_num[i, :na] = torch.from_numpy(np.asarray(obs["act_num"], dtype=np.float32))
        target[i] = int(ex["committed_action"])
    return tok_cat, tok_num, act_cat, act_ref, act_num, target


def train_student(examples: list[dict], official_bin: Path, out_dir: Path, *,
                  lr=3e-5, kl_coef=1.0, epochs=25, batch_size=16, weight_decay=0.01,
                  seed=20261117, device=None, deadline=None) -> dict:
    torch, F = _require_torch()
    if not examples:
        raise RuntimeError("no CardReward labels to train on")
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError("train deadline before the first update")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    official, packed, write_model = _model_from_bin(torch, official_bin)
    student, _, _ = _model_from_bin(torch, official_bin)
    official.to(device).eval()
    for p in official.parameters():
        p.requires_grad_(False)
    student.to(device).train()
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    n = len(examples)
    bs = min(batch_size, n)
    history = []
    best = None
    best_state = None
    for epoch in range(1, epochs + 1):
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError("train deadline; student.bin was not written")
        order = np.random.permutation(n)
        total_ce = total_kl = total = 0.0
        steps = 0
        for start in range(0, n, bs):
            if deadline is not None and time.time() >= deadline:
                raise TimeoutError("train deadline; student.bin was not written")
            idx = order[start:start + bs]
            batch = _collate(torch, examples, idx)
            batch = [x.to(device) for x in batch]
            tok_cat, tok_num, act_cat, act_ref, act_num, target = batch
            student_out = student(tok_cat, tok_num, act_cat, act_ref, act_num)
            with torch.no_grad():
                teacher_out = official(tok_cat, tok_num, act_cat, act_ref, act_num)
            logits = student_out["logits"]
            t_logits = teacher_out["logits"]
            ce = F.cross_entropy(logits, target)
            s_log = F.log_softmax(logits, dim=-1)
            t_prob = F.softmax(t_logits, dim=-1)
            # pad actions are -inf and already masked by Sts2Net; softmax is over legal columns
            kl = F.kl_div(s_log, t_prob, reduction="batchmean")
            loss = ce + kl_coef * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            total_ce += float(ce.item()) * len(idx)
            total_kl += float(kl.item()) * len(idx)
            total += float(loss.item()) * len(idx)
            steps += len(idx)
        rec = {"epoch": epoch, "ce": total_ce / steps, "kl": total_kl / steps, "loss": total / steps}
        history.append(rec)
        if best is None or rec["loss"] < best["loss"] - 1e-8:
            best = rec
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        print(json.dumps({"train": rec}), flush=True)

    student.load_state_dict(best_state)
    student.cpu().eval()
    pt = out_dir / "student.pt"
    bin_path = out_dir / "student.bin"
    torch.save({"model": student.state_dict(), "ema": student.state_dict(), "mcfg": asdict(student.cfg),
                "cfg": {"coop_prob": 1.0 if packed["encode_allies"] else 0.0},
                "inference_metadata": {"encode_allies": packed["encode_allies"]},
                "source": "sequential_teacher_cardreward_supervised",
                "official_init": str(official_bin)}, pt)
    write_model(student, str(bin_path), encode_allies=packed["encode_allies"])
    report = {
        "n_examples": n,
        "lr": lr,
        "kl_coef": kl_coef,
        "epochs": epochs,
        "batch_size": bs,
        "weight_decay": weight_decay,
        "seed": seed,
        "device": device,
        "encode_allies": packed["encode_allies"],
        "model_config": packed["config"],
        "history": history,
        "best": best,
        "student_pt": str(pt),
        "student_bin": str(bin_path),
        "init": "official STS2NET1 weights only",
        "loss": "cross_entropy(committed_action) + kl_coef * KL(official || student) on the same public CardReward states",
        "combat_protection": "no combat rows in this update; official net is frozen; KL keeps CardReward logits close to official",
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
