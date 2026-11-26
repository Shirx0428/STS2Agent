"""Same-seed paired evaluation: official play vs mixed CardReward-student play.

Official arm: official Sts2Sim.dll play + official weights only.
Mixed arm: isolated mixed-play DLL, official weights on --model, student only on
--card-reward-model. Combat and every non-CardReward decision stay on the frozen
official network. Search stays off. n is not a publishable win rate.
"""
from __future__ import annotations

import json
import os
import re
import signal
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mixed_play_patch import mixed_play_cli

# Identical to scripts/evaluate.py
LINE = re.compile(r"run 0: won=(True|False) floor=(\d+) act=(\d+) steps=(\d+) err=(.*?) potions_end=")


def official_play_cmd(dotnet: str, sim: Path, model: Path, character: str, ascension: int, seed: str) -> list[str]:
    return [dotnet, str(sim), "play", "--model", str(Path(model).resolve()), "--character", character,
            "--ascension", str(ascension), "--runs", "1", "--game-seed", seed,
            "--seed-protocol", "canonical", "--quiet"]


def mixed_cardreward_play_cmd(dotnet: str, mixed_sim: Path, official_model: Path, student_model: Path,
                              character: str, ascension: int, seed: str) -> list[str]:
    cmd = mixed_play_cli(dotnet, str(Path(mixed_sim).resolve()), str(Path(official_model).resolve()),
                         str(Path(student_model).resolve()), character, ascension, seed)
    # Guard: student is never the play --model (that would update combat).
    model_idx = cmd.index("--model")
    if Path(cmd[model_idx + 1]).resolve() != Path(official_model).resolve():
        raise RuntimeError("mixed play would not keep official weights on --model")
    if "--card-reward-model" not in cmd:
        raise RuntimeError("mixed play missing --card-reward-model")
    cr_idx = cmd.index("--card-reward-model")
    if Path(cmd[cr_idx + 1]).resolve() != Path(student_model).resolve():
        raise RuntimeError("mixed play would not pass the student on --card-reward-model")
    if str(Path(student_model).resolve()) == cmd[model_idx + 1]:
        raise RuntimeError("refusing to pass student.bin as --model")
    return cmd


def parse_official_play_stdout(stdout: str, seed: str) -> dict | None:
    line = next((ln for ln in (stdout or "").splitlines() if ln.startswith("run 0:")), "")
    m = LINE.match(line)
    if not m or m[5] != "-" or f"seed_string={seed} " not in line:
        return None
    return {"won": m[1] == "True", "floor": int(m[2]), "act": int(m[3]), "steps": int(m[4]), "error": None, "line": line}


def play_one(cmd: list[str], gamebin: Path, seed: str, out_json: Path, *,
             timeout=900, deadline=None, owned=None, stop=None, extra=None) -> dict:
    if out_json.exists():
        return json.loads(out_json.read_text())
    row = {"seed": seed, "won": False, "error": None, "command": cmd}
    if extra:
        row.update(extra)
    if stop is not None and stop():
        row["error"] = "stopped before start"
        return row
    remaining = float(timeout)
    if deadline is not None:
        remaining = min(remaining, deadline - time.time())
        if remaining <= 0:
            raise TimeoutError("eval deadline; no new official play")
    env = dict(os.environ, STS2_GAMEBIN=str(Path(gamebin).resolve()), DOTNET_PROCESSOR_COUNT="2",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                         start_new_session=True)
    if owned is not None:
        name = (extra or {}).get("arm", "play") + "_" + seed
        owned.register(p, {"world": "eval_online", "name": name, "command": cmd})
    timed = False
    try:
        stdout, stderr = p.communicate(timeout=max(0.1, remaining))
    except subprocess.TimeoutExpired:
        timed = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        stdout, stderr = p.communicate(timeout=5)
    finally:
        if owned is not None:
            owned.unregister(p)
    parsed = parse_official_play_stdout(stdout or "", seed)
    if timed or p.returncode or not parsed:
        row["error"] = ((stdout or "") + "\n" + (stderr or "")).strip()[-400:] or f"exit {p.returncode}"
        if timed:
            row["error"] = "timeout: " + (row["error"] or "play")
    else:
        row.update(parsed)
        row.pop("line", None)
    out_json.write_text(json.dumps(row) + "\n")
    return row


def evaluate_models(official_model: Path, student_model: Path, seeds: list[str], *,
                    official_sim: Path, mixed_sim: Path, gamebin: Path, dotnet: str | None,
                    character: str, ascension: int, out_dir: Path, workers: int = 4,
                    timeout=900, deadline=None, owned=None, stop=None) -> dict:
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError("eval deadline before any official play")
    dotnet = dotnet or shutil.which("dotnet") or os.path.expanduser("~/.dotnet/dotnet")
    out_dir = Path(out_dir)
    official_model = Path(official_model).resolve()
    student_model = Path(student_model).resolve()
    official_sim = Path(official_sim).resolve()
    mixed_sim = Path(mixed_sim).resolve()
    if official_sim == mixed_sim:
        raise RuntimeError("mixed-play DLL must be distinct from the official sim/bin Sts2Sim.dll")
    if official_model == student_model:
        raise RuntimeError("student.bin must be distinct from official weights")

    def run_arm(label: str, cmd_for_seed):
        games = out_dir / label / "games"

        def one(seed):
            return play_one(cmd_for_seed(seed), gamebin, seed, games / f"{seed}.json",
                            timeout=timeout, deadline=deadline, owned=owned, stop=stop,
                            extra={"arm": label})

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            rows = list(pool.map(one, seeds))
        wins = sum(bool(r.get("won") and not r.get("error")) for r in rows)
        errors = sum(bool(r.get("error")) for r in rows)
        return {
            "n": len(rows),
            "wins": wins,
            "errors": errors,
            "win_rate": wins / len(rows) if rows else None,
            "rows": rows,
        }

    official = run_arm("official", lambda seed: official_play_cmd(
        dotnet, official_sim, official_model, character, ascension, seed))
    official["model"] = str(official_model)
    official["sim"] = str(official_sim)
    official["policy"] = "official_play_greedy_all_decisions"

    mixed = run_arm("mixed_cardreward", lambda seed: mixed_cardreward_play_cmd(
        dotnet, mixed_sim, official_model, student_model, character, ascension, seed))
    mixed["official_model"] = str(official_model)
    mixed["student_card_reward_model"] = str(student_model)
    mixed["sim"] = str(mixed_sim)
    mixed["policy"] = "cardreward_student_else_frozen_official_greedy"
    mixed["search"] = False

    paired = []
    for seed, off, mix in zip(seeds, official["rows"], mixed["rows"]):
        paired.append({
            "seed": seed,
            "official_won": off.get("won") if not off.get("error") else None,
            "mixed_won": mix.get("won") if not mix.get("error") else None,
            "official_floor": off.get("floor"),
            "mixed_floor": mix.get("floor"),
            "official_error": off.get("error"),
            "mixed_error": mix.get("error"),
        })
    summary = {
        "character": character,
        "ascension": ascension,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "search": False,
        "mode": "official_play_vs_mixed_cardreward_same_seed",
        "combat_protection": "enforced_by_isolated_mixed_play_dll",
        "student_controls": "CardReward only",
        "other_decisions": "frozen official weights via --model",
        "not_a_privileged_eval": True,
        "not_a_deployable_winrate": True,
        "not_merged_with_round1_eval8": True,
        "not_merged_with_confirm8": True,
        "official": official,
        "mixed_cardreward": mixed,
        "paired": paired,
        "paired_mixed_minus_official_wins": sum(
            1 for r in paired if r["mixed_won"] is True and r["official_won"] is False
        ) - sum(
            1 for r in paired if r["mixed_won"] is False and r["official_won"] is True
        ),
        "note": (
            "Same-seed paired play only. n=16 is independent of train worlds and of the first-round "
            "eight, and is not a published win rate; do not merge with confirm8 or the first-round eval."
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
