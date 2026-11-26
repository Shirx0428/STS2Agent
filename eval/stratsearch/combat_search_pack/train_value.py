#!/usr/bin/env python3
"""Fine-tune the official Sts2Net value head on combat fight outcomes.

Data: per-child post-action combat states paired with that fight's final
(won, hp/maxhp). Split by run (fights within a run correlate). Baseline: the
official net's own v_win on the same holdout. The fine-tuned net is exported
as STS2NET1 for C# deployment; only its v_win output is consumed there.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

PACK = Path(__file__).resolve().parent
sys.path.insert(0, str(PACK.parent / "sequential_teacher_train_pack_v3"))
sys.path.insert(0, str(PACK.parent / "sequential_teacher_train_pack_v3" / ".."))  # noop guard

from features import CONTRACT_KEYS, load_observation  # noqa: E402
from sts2net1 import read_sts2net1  # noqa: E402


def harvest(out_dir: Path):
    rows = []
    for child in sorted(out_dir.glob("runs/*/CHILDREN/d*_a*_j*.json")):
        if child.name.endswith(".decision.json"):
            continue
        post = child.parent / (child.name + ".postobs.json")
        if not post.is_file():
            continue
        try:
            outcome = json.loads(child.read_text())
            if "fightWon" not in outcome or outcome.get("error"):
                continue
            obs = load_observation(post, CONTRACT_KEYS)
        except Exception:
            continue
        rows.append({"run": child.parent.parent.name, "obs": obs,
                     "won": 1 if outcome["fightWon"] else 0,
                     "hp_frac": min(1.0, outcome.get("hp", 0) / max(1, outcome.get("maxhp", 1)))})
    return rows


def collate(torch, batch):
    t = max(r["obs"]["num_tokens"] for r in batch)
    a = max(r["obs"]["num_actions"] for r in batch)
    n = len(batch)
    tok_cat = torch.zeros(n, t, 5, dtype=torch.long)
    tok_num = torch.zeros(n, t, 32, dtype=torch.float32)
    act_cat = torch.zeros(n, a, 3, dtype=torch.long)
    act_ref = torch.full((n, a, 2), -1, dtype=torch.long)
    act_num = torch.zeros(n, a, 8, dtype=torch.float32)
    won = torch.zeros(n, dtype=torch.float32)
    hp = torch.zeros(n, dtype=torch.float32)
    for i, r in enumerate(batch):
        o = r["obs"]
        nt, na = o["num_tokens"], o["num_actions"]
        tok_cat[i, :nt] = torch.from_numpy(np.asarray(o["tok_cat"], dtype=np.int32))
        tok_num[i, :nt] = torch.from_numpy(np.asarray(o["tok_num"], dtype=np.float32))
        act_cat[i, :na] = torch.from_numpy(np.asarray(o["act_cat"], dtype=np.int32))
        act_ref[i, :na] = torch.from_numpy(np.asarray(o["act_ref"], dtype=np.int32))
        act_num[i, :na] = torch.from_numpy(np.asarray(o["act_num"], dtype=np.float32))
        won[i] = r["won"]
        hp[i] = r["hp_frac"]
    return tok_cat, tok_num, act_cat, act_ref, act_num, won, hp


def load_model(torch, bin_path: Path):
    from sts2ai.model import ModelConfig, Sts2Net
    packed = read_sts2net1(bin_path)
    cfg = ModelConfig(**packed["config"])
    model = Sts2Net(cfg)
    state = {k: torch.from_numpy(v) for k, v in packed["tensors"].items()}
    model.load_state_dict(state, strict=True)
    return model, packed


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(len(scores))
    pos = labels == 1
    if pos.sum() == 0 or (~pos).sum() == 0:
        return float("nan")
    return (ranks[pos].sum() - pos.sum() * (pos.sum() - 1) / 2) / (pos.sum() * (~pos).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--unfreeze-blocks", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.repo) / "train"))
    import torch
    import torch.nn.functional as F

    rows = harvest(Path(a.data))
    runs = sorted({r["run"] for r in rows})
    rng = random.Random(20261123)
    rng.shuffle(runs)
    hold = set(runs[: max(1, len(runs) // 5)])
    train = [r for r in rows if r["run"] not in hold]
    test = [r for r in rows if r["run"] in hold]
    print(f"rows={len(rows)} train={len(train)} hold={len(test)} runs={len(runs)} hold_runs={len(hold)} "
          f"win_rate_train={sum(r['won'] for r in train)/max(1,len(train)):.3f}")

    model, packed = load_model(torch, Path(a.repo) / "weights" / "ironclad.bin")
    # freeze everything except value trunk + v_win by default
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.value_trunk.parameters():
        p.requires_grad_(True)
    for p in model.v_win.parameters():
        p.requires_grad_(True)
    if a.unfreeze_blocks > 0:
        for blk in list(model.blocks)[-a.unfreeze_blocks:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in model.final_norm.parameters():
            p.requires_grad_(True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)

    def evaluate(data):
        model.eval()
        scores, labels, losses = [], [], []
        with torch.no_grad():
            for s in range(0, len(data), 256):
                b = collate(torch, data[s:s + 256])
                tok_cat, tok_num, act_cat, act_ref, act_num, won, hp = [x.to(device) for x in b]
                out = model(tok_cat, tok_num, act_cat, act_ref, act_num)
                ll = F.binary_cross_entropy_with_logits(out["v_win"].squeeze(-1), won).item()
                losses.append(ll * len(b[0]))
                scores.extend(torch.sigmoid(out["v_win"]).squeeze(-1).cpu().tolist())
                labels.extend(won.cpu().tolist())
        model.train()
        return sum(losses) / max(1, len(data)), auc(np.array(scores), np.array(labels))

    base_ll, base_auc = evaluate(test)
    print(f"baseline official v_win: holdout logloss={base_ll:.4f} auc={base_auc:.4f}")
    for epoch in range(1, a.epochs + 1):
        order = list(range(len(train)))
        rng.shuffle(order)
        tot = 0.0
        for s in range(0, len(train), a.batch):
            b = collate(torch, [train[i] for i in order[s:s + a.batch]])
            tok_cat, tok_num, act_cat, act_ref, act_num, won, hp = [x.to(device) for x in b]
            out = model(tok_cat, tok_num, act_cat, act_ref, act_num)
            loss = F.binary_cross_entropy_with_logits(out["v_win"].squeeze(-1), won)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            tot += loss.item() * len(b[0])
        ll, au = evaluate(test)
        print(f"epoch {epoch}: train_loss={tot/len(train):.4f} holdout logloss={ll:.4f} auc={au:.4f}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.cpu().eval()
    from sts2net1 import write_sts2net1
    tensors = {k: v.numpy() for k, v in model.state_dict().items()}
    write_sts2net1(out / "combat_value.bin", packed["config"], tensors, encode_allies=packed["encode_allies"])
    torch.save({"model": model.state_dict(), "mcfg": packed["config"]}, out / "combat_value.pt")
    (out / "train_report.json").write_text(json.dumps({
        "rows": len(rows), "train": len(train), "holdout": len(test),
        "baseline": {"logloss": base_ll, "auc": base_auc},
        "final": {"logloss": ll, "auc": au},
        "epochs": a.epochs, "lr": a.lr, "unfreeze_blocks": a.unfreeze_blocks,
        "target": "v_win <-> fightWon (post-action combat states, children walked greedy to fight end)",
        "exported": str(out / "combat_value.bin")}, indent=2) + "\n")
    print("exported", out / "combat_value.bin")


if __name__ == "__main__":
    main()
