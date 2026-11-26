"""Pairwise/listwise student update from branch terminal outcomes.

Loss = ce_weight * CE(committed action over the full legal action space)
     + pair_weight * outcome-pair ranking over the teacher's candidates
     + kl_coef * zero-safe KL(official || student) on the same public states.

Pair policy (handover §9): pairs whose single-future terminals differ drive
the ranking; ties are downweighted and only push toward greedy. Incomplete
rollouts were dropped at harvest time, never imputed. Export is always the
final epoch; every logged metric must be finite (fixes the v2 NaN export bug).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fixes import FiniteHistory, legal_action_mask, masked_kl_div
from sts2net1 import read_sts2net1

MAX_CANDIDATES = 4


def _require_torch():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError("training needs the repo's PyTorch (train/requirements.txt)") from exc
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


def _collate(torch, groups, index):
    batch = [groups[i] for i in index]
    t = max(g["obs"]["num_tokens"] for g in batch)
    a = max(g["obs"]["num_actions"] for g in batch)
    c = max(len(g["candidates"]) for g in batch)
    if c > MAX_CANDIDATES:
        raise ValueError(f"group with {c} candidates exceeds cap {MAX_CANDIDATES}")
    n = len(batch)
    tok_cat = torch.zeros(n, t, 5, dtype=torch.long)
    tok_num = torch.zeros(n, t, 32, dtype=torch.float32)
    act_cat = torch.zeros(n, a, 3, dtype=torch.long)
    act_ref = torch.full((n, a, 2), -1, dtype=torch.long)
    act_num = torch.zeros(n, a, 8, dtype=torch.float32)
    num_actions = torch.zeros(n, dtype=torch.long)
    committed = torch.zeros(n, dtype=torch.long)
    cand_idx = torch.zeros(n, c, dtype=torch.long)
    cand_mask = torch.zeros(n, c, dtype=torch.bool)
    cand_win = torch.zeros(n, c, dtype=torch.long)
    cand_greedy = torch.zeros(n, c, dtype=torch.bool)
    for i, g in enumerate(batch):
        obs = g["obs"]
        nt, na = obs["num_tokens"], obs["num_actions"]
        tok_cat[i, :nt] = torch.from_numpy(np.asarray(obs["tok_cat"], dtype=np.int32))
        tok_num[i, :nt] = torch.from_numpy(np.asarray(obs["tok_num"], dtype=np.float32))
        act_cat[i, :na] = torch.from_numpy(np.asarray(obs["act_cat"], dtype=np.int32))
        act_ref[i, :na] = torch.from_numpy(np.asarray(obs["act_ref"], dtype=np.int32))
        act_num[i, :na] = torch.from_numpy(np.asarray(obs["act_num"], dtype=np.float32))
        num_actions[i] = na
        committed[i] = int(g["committed_action"])
        for j, cand in enumerate(g["candidates"]):
            cand_idx[i, j] = cand["index"]
            cand_mask[i, j] = True
            cand_win[i, j] = cand["win"]
            cand_greedy[i, j] = bool(cand["greedy"])
    return tok_cat, tok_num, act_cat, act_ref, act_num, num_actions, committed, cand_idx, cand_mask, cand_win, cand_greedy


def _pair_loss(F, z, cand_mask, cand_win, cand_greedy, tie_weight, tau):
    """Outcome-pair ranking. z: [B, C] student logits at candidate slots."""
    import torch
    n, c = z.shape
    weighted_sum = z.new_zeros(())
    n_pairs = z.new_zeros(())
    for i in range(c - 1):
        for j in range(i + 1, c):
            both = cand_mask[:, i] & cand_mask[:, j]
            if not bool(both.any()):
                continue
            wi, wj = cand_win[:, i], cand_win[:, j]
            gi, gj = cand_greedy[:, i], cand_greedy[:, j]
            differs = both & (wi != wj)
            tie = both & (wi == wj)
            tie_prefers_i = tie & gi & ~gj
            tie_prefers_j = tie & ~gi & gj
            weight = differs.to(z.dtype) + tie_weight * (tie_prefers_i | tie_prefers_j).to(z.dtype)
            dir_diff = (wi > wj).to(z.dtype) - (wj > wi).to(z.dtype)
            dir_tie = (gi & ~gj).to(z.dtype) - (gj & ~gi).to(z.dtype)
            direction = torch.where(differs, dir_diff, dir_tie)
            margin = direction * (z[:, i] - z[:, j])
            loss_ij = F.softplus(-margin / tau)
            weighted_sum = weighted_sum + (weight * loss_ij).sum()
            n_pairs = n_pairs + both.to(z.dtype).sum()
    # normalize by the number of considered pairs so tie downweighting scales
    # the pair's absolute contribution instead of cancelling in a weight sum
    return weighted_sum / n_pairs.clamp_min(1.0), float(n_pairs.item())


def train_pairwise(groups: list[dict], official_bin: Path, out_dir: Path, *,
                   lr=3e-5, kl_coef=1.0, ce_weight=1.0, pair_weight=1.0, tie_weight=0.1,
                   tau=1.0, epochs=25, batch_size=16, weight_decay=0.01,
                   seed=20261119, device=None, deadline=None) -> dict:
    torch, F = _require_torch()
    if not groups:
        raise RuntimeError("no listwise groups to train on")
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
    n = len(groups)
    bs = min(batch_size, n)
    history = FiniteHistory()
    last = None
    for epoch in range(1, epochs + 1):
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError("train deadline hit; student weights were not exported")
        order = np.random.permutation(n)
        sums = {"ce": 0.0, "pair": 0.0, "kl": 0.0, "loss": 0.0}
        steps = 0
        for start in range(0, n, bs):
            if deadline is not None and time.time() >= deadline:
                raise TimeoutError("train deadline hit; student weights were not exported")
            idx = order[start:start + bs]
            batch = [x.to(device) for x in _collate(torch, groups, idx)]
            tok_cat, tok_num, act_cat, act_ref, act_num, num_actions, committed, cand_idx, cand_mask, cand_win, cand_greedy = batch
            student_logits = student(tok_cat, tok_num, act_cat, act_ref, act_num)["logits"]
            with torch.no_grad():
                teacher_logits = official(tok_cat, tok_num, act_cat, act_ref, act_num)["logits"]
            ce = F.cross_entropy(student_logits, committed)
            legal = legal_action_mask(torch, num_actions, student_logits.shape[1])
            kl = masked_kl_div(F, student_logits, teacher_logits, legal)
            z = torch.gather(student_logits, 1, cand_idx)
            pair, _ = _pair_loss(F, z, cand_mask, cand_win, cand_greedy, tie_weight, tau)
            loss = ce_weight * ce + pair_weight * pair + kl_coef * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            for key, val in (("ce", ce), ("pair", pair), ("kl", kl), ("loss", loss)):
                sums[key] += float(val.item()) * len(idx)
            steps += len(idx)
        last = history.add(epoch=epoch, **{k: sums[k] / steps for k in sums})
        print(json.dumps({"train": last}), flush=True)

    student.cpu().eval()
    pt = out_dir / "student.pt"
    bin_path = out_dir / "student.bin"
    torch.save({"model": student.state_dict(), "ema": student.state_dict(), "mcfg": asdict(student.cfg),
                "cfg": {"coop_prob": 1.0 if packed["encode_allies"] else 0.0},
                "inference_metadata": {"encode_allies": packed["encode_allies"]},
                "source": "branch_terminal_pairwise_v3",
                "official_init": str(official_bin)}, pt)
    write_model(student, str(bin_path), encode_allies=packed["encode_allies"])
    report = {
        "n_groups": n,
        "n_candidates": sum(len(g["candidates"]) for g in groups),
        "hyper": {"lr": lr, "kl_coef": kl_coef, "ce_weight": ce_weight, "pair_weight": pair_weight,
                  "tie_weight": tie_weight, "tau": tau, "epochs": epochs, "batch_size": bs,
                  "weight_decay": weight_decay, "seed": seed},
        "device": device,
        "encode_allies": packed["encode_allies"],
        "model_config": packed["config"],
        "history": history.rows,
        "exported_epoch": epochs,
        "export_policy": "final epoch; v2 exported a NaN-frozen epoch-1 checkpoint, fixed here",
        "student_pt": str(pt),
        "student_bin": str(bin_path),
        "init": "official STS2NET1 weights only",
        "loss": ("ce_weight*CE(committed) + pair_weight*outcome-pair ranking "
                 "+ kl_coef*zero-safe KL(official||student)"),
        "combat_protection": "no combat rows; official net frozen; mixed play routes combat to official",
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="sts2ai repo root")
    ap.add_argument("--collection", required=True, help="existing collection output dir (with worlds/)")
    ap.add_argument("--out", required=True, help="new output dir for this training run")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--device", default="")
    ap.add_argument("--min-groups", type=int, default=80)
    ap.add_argument("--deadline-minutes", type=float, default=20.0)
    a = ap.parse_args(argv)
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(repo / "train"))
    from pairwise_labels import groups_without_tensors, harvest_groups

    out = Path(a.out).resolve()
    if out.exists():
        raise SystemExit(f"REFUSE: {out} already exists")
    import hashlib
    protected = {}
    for rel in ("sim/bin/Release/net9.0/Sts2Sim.dll", "weights/ironclad.bin",
                "eval/stratsearch/multidecision_teacher/binary_teacher/Sts2Sim.dll",
                "eval/stratsearch/multidecision_teacher/binary_teacher_prefix_20261117/Sts2Sim.dll"):
        p = repo / rel
        protected[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    bundle = harvest_groups(Path(a.collection).resolve())
    print(json.dumps({k: bundle[k] for k in ("n_worlds", "n_groups", "n_outcome_pairs", "n_changed_from_greedy")}))
    if bundle["n_groups"] < a.min_groups:
        raise SystemExit(f"REFUSE: only {bundle['n_groups']} groups (< {a.min_groups})")
    out.mkdir(parents=True)
    (out / "labels_pairwise.json").write_text(json.dumps(groups_without_tensors(bundle), indent=2) + "\n")
    (out / "protected.before.json").write_text(json.dumps(protected, indent=2) + "\n")
    report = train_pairwise(bundle["groups"], repo / "weights" / "ironclad.bin", out / "student",
                            epochs=a.epochs, device=a.device or None,
                            deadline=time.time() + a.deadline_minutes * 60)
    after = {}
    for rel in protected:
        p = repo / rel
        after[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    if after != protected:
        raise SystemExit("REFUSE: protected file changed during training")
    (out / "protected.after.json").write_text(json.dumps({"protected_unchanged": True, "after": after}, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("n_groups", "exported_epoch", "student_bin")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
