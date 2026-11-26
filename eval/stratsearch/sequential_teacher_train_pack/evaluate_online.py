"""Same-seed official-play evaluation. Ordinary greedy `play`, not a privileged teacher eval.

The command is the official scripts/evaluate.py CLI, plus `--seed-protocol canonical`.
SimMain defaults to legacy; this pack samples and labels seeds with the canonical protocol.
The result line parser is the same regex and success rule as scripts/evaluate.py.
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

# Identical to scripts/evaluate.py
LINE = re.compile(r"run 0: won=(True|False) floor=(\d+) act=(\d+) steps=(\d+) err=(.*?) potions_end=")


def official_play_cmd(dotnet: str, sim: Path, model: Path, character: str, ascension: int, seed: str) -> list[str]:
    return [dotnet, str(sim), "play", "--model", str(Path(model).resolve()), "--character", character,
            "--ascension", str(ascension), "--runs", "1", "--game-seed", seed,
            "--seed-protocol", "canonical", "--quiet"]


def parse_official_play_stdout(stdout: str, seed: str) -> dict | None:
    line = next((ln for ln in (stdout or "").splitlines() if ln.startswith("run 0:")), "")
    m = LINE.match(line)
    if not m or m[5] != "-" or f"seed_string={seed} " not in line:
        return None
    return {"won": m[1] == "True", "floor": int(m[2]), "act": int(m[3]), "steps": int(m[4]), "error": None, "line": line}


def play_one(dotnet: str, sim: Path, model: Path, gamebin: Path, seed: str, character: str,
             ascension: int, out_json: Path, timeout=900, deadline=None, owned=None,
             stop=None) -> dict:
    if out_json.exists():
        return json.loads(out_json.read_text())
    row = {"seed": seed, "won": False, "error": None, "model": str(model)}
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
    cmd = official_play_cmd(dotnet, sim, model, character, ascension, seed)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                         start_new_session=True)
    if owned is not None:
        owned.register(p, {"world": "eval_online", "name": f"play_{Path(model).stem}_{seed}", "command": cmd})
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
            row["error"] = "timeout: " + (row["error"] or "official play")
    else:
        row.update(parsed)
        row.pop("line", None)
    out_json.write_text(json.dumps(row) + "\n")
    return row


def evaluate_models(official_model: Path, student_model: Path, seeds: list[str], *,
                    sim: Path, gamebin: Path, dotnet: str | None, character: str, ascension: int,
                    out_dir: Path, workers: int = 8, timeout=900, deadline=None,
                    owned=None, stop=None) -> dict:
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError("eval deadline before any official play")
    dotnet = dotnet or shutil.which("dotnet") or os.path.expanduser("~/.dotnet/dotnet")
    out_dir = Path(out_dir)
    results = {}
    for label, model in (("official", official_model), ("student", student_model)):
        games = out_dir / label / "games"

        def one(seed, _model=model):
            return play_one(dotnet, sim, _model, gamebin, seed, character, ascension, games / f"{seed}.json",
                            timeout=timeout, deadline=deadline, owned=owned, stop=stop)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            rows = list(pool.map(one, seeds))
        wins = sum(bool(r.get("won") and not r.get("error")) for r in rows)
        errors = sum(bool(r.get("error")) for r in rows)
        results[label] = {
            "model": str(model),
            "n": len(rows),
            "wins": wins,
            "errors": errors,
            "win_rate": wins / len(rows) if rows else None,
            "rows": rows,
        }
    paired = []
    for seed, off, stu in zip(seeds, results["official"]["rows"], results["student"]["rows"]):
        paired.append({
            "seed": seed,
            "official_won": off.get("won") if not off.get("error") else None,
            "student_won": stu.get("won") if not stu.get("error") else None,
            "official_floor": off.get("floor"),
            "student_floor": stu.get("floor"),
            "official_error": off.get("error"),
            "student_error": stu.get("error"),
        })
    summary = {
        "character": character,
        "ascension": ascension,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "search": False,
        "cli": "scripts/evaluate.py play flags plus --seed-protocol canonical",
        "parser": "scripts/evaluate.py LINE and err=='-' success rule",
        "mode": "official_play_greedy_zero_search_same_seed",
        "not_a_privileged_eval": True,
        "not_a_deployable_winrate": True,
        "official": results["official"],
        "student": results["student"],
        "paired": paired,
        "paired_student_minus_official_wins": sum(
            1 for r in paired if r["student_won"] is True and r["official_won"] is False
        ) - sum(
            1 for r in paired if r["student_won"] is False and r["official_won"] is True
        ),
        "note": "First-round same-seed paired play only. n=8 is independent of train worlds and is not a published win rate; do not merge with confirm8 or old evals.",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
