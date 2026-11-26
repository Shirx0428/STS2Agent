"""DAgger v4: harvest fork-teacher nodes and train on expected-win labels.

Groups come from a daggerfork run output: each node has the public
observation plus per-candidate mean_win over K forked futures. Loss =
ce_weight * CE(expected-win argmax action) + pair term where each pair's
weight scales with |mean_win_i - mean_win_j| (ties downweighted toward
official greedy) + zero-safe KL anchor to the official net. Export is the
final epoch; every metric must be finite.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PACK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACK_DIR.parent / "sequential_teacher_train_pack_v3"))

from features import CONTRACT_KEYS, load_observation  # noqa: E402
from fixes import FiniteHistory, legal_action_mask, masked_kl_div  # noqa: E402
from sts2net1 import read_sts2net1  # noqa: E402
from train_pairwise import _model_from_bin, _require_torch  # noqa: E402

TIE_GREEDY_WEIGHT = 0.05


def harvest_dagger(out_dir: Path, allowed=CONTRACT_KEYS) -> dict:
    out_dir = Path(out_dir)
    if not (out_dir / "PRIVATE_LABELS").is_dir() and not (out_dir / "worlds").is_dir():
        raise FileNotFoundError(f"{out_dir} is not a daggerfork run or collection")
    run_dirs = []
    worlds = sorted(p for p in (out_dir / "worlds").glob("*") if p.is_dir()) if (out_dir / "worlds").is_dir() else [out_dir]
    groups = []
    per_world = []
    for w in worlds:
        n_groups = 0
        for forks_path in sorted((w / "PUBLIC").glob("node*.forks.json")):
            row = json.loads(forks_path.read_text())
            obs_path = forks_path.with_name(forks_path.name.replace(".forks.json", ".observation.json"))
            cands = [o for o in row.get("outcomes") or [] if o.get("valid_futures", 0) > 0 and o.get("mean_win") is not None]
            if len(cands) < 2:
                continue
            try:
                obs = load_observation(obs_path, allowed)
            except (OSError, ValueError, KeyError):
                continue
            if not all(0 <= c["action"] < obs["num_actions"] for c in cands):
                continue
            expert = max(cands, key=lambda c: (c["mean_win"], c["action"] == row.get("student_action")))["action"]
            groups.append({
                "world_id": w.name, "ordinal": row.get("eligible_ordinal"), "floor": row.get("floor"),
                "type": row.get("type"), "student_action": row.get("student_action"),
                "official_greedy": row.get("official_greedy"), "expert_action": expert,
                "observation_path": str(obs_path),
                "candidates": [{"index": c["action"], "mean_win": float(c["mean_win"]),
                                "valid_futures": c["valid_futures"]} for c in cands],
                "obs": obs,
            })
            n_groups += 1
        term = w / "PRIVATE_LABELS" / "terminal.json"
        per_world.append({"world_id": w.name, "n_groups": n_groups,
                          "valid_terminal": (json.loads(term.read_text()).get("valid_terminal") if term.is_file() else None)})
    return {"n_groups": len(groups), "worlds": per_world, "groups": groups,
            "label_kind": "dagger_kfuture_expected_win"}


def _collate(torch, groups, index):
    batch = [groups[i] for i in index]
    t = max(g["obs"]["num_tokens"] for g in batch)
    a = max(g["obs"]["num_actions"] for g in batch)
    c = max(len(g["candidates"]) for g in batch)
    n = len(batch)
    tok_cat = torch.zeros(n, t, 5, dtype=torch.long)
    tok_num = torch.zeros(n, t, 32, dtype=torch.float32)
    act_cat = torch.zeros(n, a, 3, dtype=torch.long)
    act_ref = torch.full((n, a, 2), -1, dtype=torch.long)
    act_num = torch.zeros(n, a, 8, dtype=torch.float32)
    num_actions = torch.zeros(n, dtype=torch.long)
    expert = torch.zeros(n, dtype=torch.long)
    cand_idx = torch.zeros(n, c, dtype=torch.long)
    cand_mask = torch.zeros(n, c, dtype=torch.bool)
    cand_mw = torch.zeros(n, c, dtype=torch.float32)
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
        expert[i] = int(g["expert_action"])
        for j, cand in enumerate(g["candidates"]):
            cand_idx[i, j] = cand["index"]
            cand_mask[i, j] = True
            cand_mw[i, j] = cand["mean_win"]
            cand_greedy[i, j] = cand["index"] == g["official_greedy"]
    return tok_cat, tok_num, act_cat, act_ref, act_num, num_actions, expert, cand_idx, cand_mask, cand_mw, cand_greedy


def _pair_loss_cont(F, z, cand_mask, cand_mw, cand_greedy, tau):
    """Weighted ranking on expected-win gaps; zero gap pulls weakly to greedy."""
    import torch
    n, c = z.shape
    weighted = z.new_zeros(())
    pairs = z.new_zeros(())
    for i in range(c - 1):
        for j in range(i + 1, c):
            both = cand_mask[:, i] & cand_mask[:, j]
            if not bool(both.any()):
                continue
            delta = cand_mw[:, i] - cand_mw[:, j]
            zero = both & (delta == 0)
            nonzero = both & (delta != 0)
            w_evidence = torch.clamp(delta.abs() * 2.0, max=1.0) * nonzero.to(z.dtype)
            dir_evidence = torch.sign(delta)
            w_tie = TIE_GREEDY_WEIGHT * zero.to(z.dtype)
            gi, gj = cand_greedy[:, i], cand_greedy[:, j]
            dir_tie = (gi & ~gj).to(z.dtype) - (gj & ~gi).to(z.dtype)
            weight = w_evidence + w_tie
            direction = torch.where(nonzero, dir_evidence, dir_tie)
            margin = direction * (z[:, i] - z[:, j])
            loss_ij = F.softplus(-margin / tau)
            weighted = weighted + (weight * loss_ij).sum()
            pairs = pairs + both.to(z.dtype).sum()
    return weighted / pairs.clamp_min(1.0), float(pairs.item())


def train_dagger(groups, official_bin: Path, out_dir: Path, *, lr=3e-5, kl_coef=1.0,
                 ce_weight=1.0, pair_weight=1.0, tau=1.0, epochs=25, batch_size=16,
                 weight_decay=0.01, seed=20261120, device=None, deadline=None) -> dict:
    torch, F = _require_torch()
    if not groups:
        raise RuntimeError("no DAgger groups to train on")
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
    for epoch in range(1, epochs + 1):
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError("train deadline; student weights were not exported")
        order = np.random.permutation(n)
        sums = {"ce": 0.0, "pair": 0.0, "kl": 0.0, "loss": 0.0}
        steps = 0
        for start in range(0, n, bs):
            idx = order[start:start + bs]
            batch = [x.to(device) for x in _collate(torch, groups, idx)]
            tok_cat, tok_num, act_cat, act_ref, act_num, num_actions, expert, cand_idx, cand_mask, cand_mw, cand_greedy = batch
            s_logits = student(tok_cat, tok_num, act_cat, act_ref, act_num)["logits"]
            with torch.no_grad():
                t_logits = official(tok_cat, tok_num, act_cat, act_ref, act_num)["logits"]
            ce = F.cross_entropy(s_logits, expert)
            legal = legal_action_mask(torch, num_actions, s_logits.shape[1])
            kl = masked_kl_div(F, s_logits, t_logits, legal)
            z = torch.gather(s_logits, 1, cand_idx)
            pair, _ = _pair_loss_cont(F, z, cand_mask, cand_mw, cand_greedy, tau)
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
    from dataclasses import asdict
    student.cpu().eval()
    pt = out_dir / "student.pt"
    bin_path = out_dir / "student.bin"
    torch.save({"model": student.state_dict(), "ema": student.state_dict(), "mcfg": asdict(student.cfg),
                "cfg": {"coop_prob": 1.0 if packed["encode_allies"] else 0.0},
                "inference_metadata": {"encode_allies": packed["encode_allies"]},
                "source": "dagger_kfuture_expected_win_v4", "official_init": str(official_bin)}, pt)
    write_model(student, str(bin_path), encode_allies=packed["encode_allies"])
    report = {"n_groups": n, "device": device, "epochs": epochs, "exported_epoch": epochs,
              "hyper": {"lr": lr, "kl_coef": kl_coef, "ce_weight": ce_weight, "pair_weight": pair_weight,
                        "tau": tau, "tie_greedy_weight": TIE_GREEDY_WEIGHT, "seed": seed},
              "history": history.rows, "student_bin": str(bin_path), "student_pt": str(pt),
              "loss": "CE(expected-win argmax) + |Δmean_win|-weighted pairwise + zero-safe KL",
              "init": "official STS2NET1 weights only",
              "dagger_iteration": 1, "walked_by": "v3 wide pairwise student"}
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
