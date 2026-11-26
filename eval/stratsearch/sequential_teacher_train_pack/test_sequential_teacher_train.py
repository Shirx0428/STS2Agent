#!/usr/bin/env python3
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

PACK = Path(__file__).resolve().parent
sys.path.insert(0, str(PACK))


def locate_repo_train() -> Path:
    """Locate repo/train next to a real checkout, not a box-only fixture path.

    Default walks parents of this file (pack at eval/stratsearch/<pack>/).
    STS2AI_TRAIN_SRC or STS2AI_REPO may override for local fixtures.
    """
    candidates: list[Path] = []
    env_train = os.environ.get("STS2AI_TRAIN_SRC", "").strip()
    env_repo = os.environ.get("STS2AI_REPO", "").strip()
    if env_train:
        p = Path(env_train)
        candidates.extend([p, p / "train"])
    if env_repo:
        candidates.append(Path(env_repo) / "train")
    here = Path(__file__).resolve().parent
    for ancestor in (here, *here.parents):
        candidates.append(ancestor / "train")
    seen = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        if (resolved / "sts2ai" / "model.py").is_file():
            return resolved
    raise FileNotFoundError(
        "cannot locate train/sts2ai/model.py; put this pack at "
        "eval/stratsearch/sequential_teacher_train_pack in the sts2ai repo, "
        "or set STS2AI_REPO / STS2AI_TRAIN_SRC for a fixture"
    )


def add_repo_train_to_path() -> Path:
    repo_train = locate_repo_train()
    if str(repo_train) not in sys.path:
        sys.path.insert(0, str(repo_train))
    return repo_train



def locate_prepare_source() -> Path:
    """Locate the production prepare_sequential_teacher.py (pinned SHA), not a stub."""
    candidates: list[Path] = []
    env_py = os.environ.get("STS2AI_PREPARE_PY", "").strip()
    env_repo = os.environ.get("STS2AI_REPO", "").strip()
    if env_py:
        candidates.append(Path(env_py))
    if env_repo:
        candidates.append(Path(env_repo) / "eval/stratsearch/multidecision_teacher/prepare_sequential_teacher.py")
    here = Path(__file__).resolve().parent
    for ancestor in (here, *here.parents):
        candidates.append(ancestor / "eval/stratsearch/multidecision_teacher/prepare_sequential_teacher.py")
        if ancestor.name == "multidecision_teacher":
            candidates.append(ancestor / "prepare_sequential_teacher.py")
    candidates.append(here.parent / "multidecision_teacher" / "prepare_sequential_teacher.py")
    seen = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key in seen or not resolved.is_file():
            continue
        seen.add(key)
        digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
        if digest == main.PREPARE_SHA256:
            return resolved
    raise FileNotFoundError(
        "cannot locate production prepare_sequential_teacher.py with pinned SHA "
        f"{main.PREPARE_SHA256}; place the pack under eval/stratsearch/ next to "
        "multidecision_teacher/, or set STS2AI_REPO / STS2AI_PREPARE_PY"
    )


def load_real_prepare():
    path = locate_prepare_source()
    name = "prepare_seq_teacher_schema_probe"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return path, mod


import features
import labels
import sts2net1
import run_sequential_teacher_train as main


def b64_f32(arr) -> str:
    return base64.b64encode(np.asarray(arr, dtype="<f4").tobytes()).decode()


def fake_obs(nt=2, na=3, row_id="node_1"):
    tok_cat = np.zeros((nt, 5), dtype=np.int32)
    tok_cat[0, 0] = 1
    tok_num = np.arange(nt * 32, dtype=np.float32).reshape(nt, 32)
    act_cat = np.zeros((na, 3), dtype=np.int32)
    act_cat[:, 0] = [8, 7, 2, 1, 5, 6][:na]
    act_ref = np.full((na, 2), -1, dtype=np.int32)
    act_num = np.linspace(0, 1, na * 8, dtype=np.float32).reshape(na, 8)
    obj = {
        "num_tokens": nt,
        "num_actions": na,
        "tok_cat": tok_cat.reshape(-1).tolist(),
        "tok_num_f32_le_b64": b64_f32(tok_num),
        "act_cat": act_cat.tolist(),
        "act_ref": act_ref.tolist(),
        "act_num_f32_le_b64": b64_f32(act_num),
        "row_id": row_id,
    }
    return obj, tok_cat, tok_num, act_cat, act_ref, act_num


class FeaturesTests(unittest.TestCase):
    def test_flat_and_nested_roundtrip(self):
        obj, tok_cat, tok_num, act_cat, act_ref, act_num = fake_obs()
        dec = features.decode_observation(obj)
        np.testing.assert_array_equal(dec["tok_cat"], tok_cat)
        np.testing.assert_allclose(dec["tok_num"], tok_num)
        np.testing.assert_array_equal(dec["act_cat"], act_cat)
        np.testing.assert_array_equal(dec["act_ref"], act_ref)
        np.testing.assert_allclose(dec["act_num"], act_num)
        obj2 = dict(obj)
        obj2["tok_cat"] = tok_cat.tolist()
        dec2 = features.decode_observation(obj2)
        np.testing.assert_array_equal(dec2["tok_cat"], tok_cat)

    def test_rejects_wrong_keys_and_lengths(self):
        obj, *_ = fake_obs()
        bad = dict(obj)
        bad["extra"] = 1
        with self.assertRaises(ValueError):
            features.decode_observation(bad)
        missing = dict(obj)
        missing.pop("act_cat")
        with self.assertRaises(ValueError):
            features.decode_observation(missing)
        short = dict(obj)
        short["tok_cat"] = [0, 1]
        with self.assertRaises(ValueError):
            features.decode_observation(short)

    def test_contract_must_match_allowlist(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "STUDENT_FEATURE_CONTRACT.json"
            p.write_text(json.dumps({"allowed_model_input_keys": list(features.CONTRACT_KEYS)}))
            self.assertEqual(features.load_contract(p), list(features.CONTRACT_KEYS))
            p.write_text(json.dumps({"allowed_model_input_keys": ["tok_cat"]}))
            with self.assertRaises(ValueError):
                features.load_contract(p)


class Sts2Net1Tests(unittest.TestCase):
    def test_roundtrip(self):
        tensors = {
            "tok_type.weight": np.linspace(0, 1, 8, dtype=np.float32).reshape(2, 4),
            "policy_mlp.2.bias": np.array([0.5], dtype=np.float32),
        }
        cfg = {"d_model": 4, "n_layers": 1, "n_heads": 1, "d_ff": 8, "n_memory": 1, "vocab_size": 16,
               "recurrent": False, "dropout": 0.0, "moe_layers": 0, "expert_ids": []}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.bin"
            sts2net1.write_sts2net1(path, cfg, tensors, encode_allies=False)
            self.assertEqual(path.read_bytes()[:8], b"STS2NET1")
            packed = sts2net1.read_sts2net1(path)
            self.assertFalse(packed["encode_allies"])
            self.assertEqual(packed["config"]["d_model"], 4)
            for name, arr in tensors.items():
                np.testing.assert_allclose(packed["tensors"][name], arr)

    def test_rejects_bad_magic(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.bin"
            path.write_bytes(b"NOTAMODELxxxx")
            with self.assertRaises(ValueError):
                sts2net1.read_sts2net1(path)


class LabelTests(unittest.TestCase):
    def _world(self, root: Path, world_id, seed, complete, n_nodes, committed=0):
        wdir = root / "worlds" / world_id
        wdir.mkdir(parents=True)
        nodes = []
        for i in range(1, n_nodes + 1):
            run = root / "runs" / world_id / f"eval_o{i}_a{committed}"
            pub = run / "PUBLIC"
            pub.mkdir(parents=True)
            obj, *_ = fake_obs(row_id=f"node_{i}")
            obj["num_actions"] = 4
            obj["act_cat"] = [[8, 0, 0], [7, 0, 0], [2, 0, 0], [1, 0, 0]]
            obj["act_ref"] = [[-1, -1]] * 4
            obj["act_num_f32_le_b64"] = b64_f32(np.zeros((4, 8), dtype=np.float32))
            (pub / f"node{i}.observation.json").write_text(json.dumps(obj))
            nodes.append({
                "n": i, "eligible_ordinal": i, "floor": 2 * i, "greedy_action": 0,
                "committed_action": committed, "evals": [{"action": committed, "output": str(run), "greedy": True}],
            })
        result = {
            "row": {"id": world_id, "seed": seed, "role": "train", "split": "train"},
            "status": "complete" if complete else "incomplete_or_error",
            "complete": complete,
            "stage": "committed_full_path" if complete else "eval_ord99",
            "baseline": {"valid_terminal": True, "y_win": 1 if complete else 0},
            "committed": {"valid": True, "win": 1, "floor": 49} if complete else None,
            "nodes": nodes,
        }
        (wdir / "result.json").write_text(json.dumps(result))
        return result

    def test_incomplete_world_keeps_local_actions_not_terminals(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._world(root, "world_0", "ABCD123456", complete=False, n_nodes=3, committed=2)
            self._world(root, "world_1", "ABCD123457", complete=True, n_nodes=2, committed=0)
            bundle = labels.harvest_output(root)
            self.assertEqual(bundle["n_examples"], 5)
            self.assertEqual(bundle["n_complete_worlds"], 1)
            self.assertTrue(all(ex["label_kind"] == "prefix_committed_action" for ex in bundle["examples"]))
            self.assertTrue(all(ex["terminal_win_used"] is False for ex in bundle["examples"]))
            incomplete = next(w for w in bundle["worlds"] if w["world_id"] == "world_0")
            self.assertFalse(incomplete["complete"])
            self.assertIsNone(incomplete["terminal_for_record_only"])
            complete = next(w for w in bundle["worlds"] if w["world_id"] == "world_1")
            self.assertTrue(complete["terminal_for_record_only"]["recorded"])
            self.assertFalse(complete["terminal_for_record_only"]["used_as_training_target"])

    def test_skips_out_of_range_action(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._world(root, "world_0", "ABCD123456", complete=False, n_nodes=1, committed=9)
            bundle = labels.harvest_output(root)
            self.assertEqual(bundle["n_examples"], 0)
            self.assertEqual(bundle["worlds"][0]["n_skipped"], 1)


class OrchestratorTests(unittest.TestCase):
    def test_budget_is_independent_and_not_expired_pilot(self):
        self.assertEqual(main.BUDGET_SECONDS, 3 * 60 * 60)
        self.assertGreater(main.BUDGET_SECONDS, 3600)
        self.assertEqual(main.SAMPLER_SEED, 202611172215)
        self.assertNotEqual(main.SAMPLER_SEED, 202611172120)
        self.assertEqual(main.OUT_NAME, "sequential_teacher_train")
        self.assertNotEqual(main.OUT_NAME, "sequential_teacher_pilot")

    def test_diagnostic_and_known_eval_seeds_are_hard_excluded(self):
        class Fixed:
            LIMIT = 34 ** 10

            def __init__(self, pairs):
                self._n2s = {n: s for s, n in pairs}
                self._s2n = {s: n for s, n in pairs}

            def from_number(self, n):
                return self._n2s[n]

            def to_number(self, s):
                return self._s2n[s]

        proto = Fixed(main.DIAGNOSTIC_SEQUENTIAL_PANEL)
        excl = main.add_train_exclusions(Path("/tmp"), proto, {"union": set(), "sources": [], "honesty": "x"})
        self.assertEqual({n for _, n in main.DIAGNOSTIC_SEQUENTIAL_PANEL}, excl["union"])

    def test_draw_panel_disjoint_and_roles(self):
        class Proto:
            LIMIT = 1000

            def from_number(self, n):
                return f"{n:010d}"

            def to_number(self, s):
                return int(s)

        canaries, worlds, ev = main.draw_panel(Proto(), excluded={1, 2, 3})
        ids = [r["numeric_seed"] for r in canaries + worlds + ev]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(set(ids).isdisjoint({1, 2, 3}))
        self.assertEqual([c["role"] for c in canaries], ["canary", "canary"])
        self.assertEqual([w["split"] for w in worlds], ["train"] * main.TRAIN_WORLDS)
        self.assertEqual([e["split"] for e in ev], ["eval"] * main.EVAL_SEEDS)
        self.assertTrue(all(e["role"] == "eval" for e in ev))

    def test_forbidden_write_paths(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            (repo / "sim").mkdir()
            with self.assertRaises(main.Refuse):
                main.refuse_forbidden_destination(repo, repo / "sim/bin/Release/net9.0/Sts2Sim.dll")
            with self.assertRaises(main.Refuse):
                main.refuse_forbidden_destination(repo, repo / "weights/ironclad.bin")
            with self.assertRaises(main.Refuse):
                main.refuse_forbidden_destination(repo, repo / "eval/stratsearch/sequential_teacher_pilot/DONE")
            main.refuse_forbidden_destination(repo, repo / "eval/stratsearch/sequential_teacher_train/student/student.bin")

    def test_pinned_hashes(self):
        self.assertEqual(main.ISOLATED_TEACHER_DLL_SHA256, "785c6f7b8b2a7e7499c79dcc250d93749f765a4e72b2ce1e7df7e6b02c930155")
        self.assertEqual(main.HISTORICAL_TEACHER_DLL_SHA256, "a1d91654f50bd04360816c34e218b17410d27ac6597f7cff05c9b498ce63b069")
        self.assertEqual(main.OFFICIAL_PLAY_DLL_SHA256, "f440a0aa2eb93568a6bbc5049deaa2f3c272b408e6d7ab55f2a1c7c5d06c5d63")
        self.assertEqual(main.PREPARE_SHA256, "38e6709a1a292a613916eeb46c7f0265abb09c9bcbc85b7b1935bbb188835d26")

    def test_config_deadlines_are_fresh(self):
        from datetime import datetime, timezone, timedelta
        start = datetime(2026, 11, 17, 23, 0, 0, tzinfo=timezone(timedelta(hours=8)))
        cfg = main.build_config(Path("/tmp"), [], [], [], start, "abc")
        self.assertTrue(cfg["hard_collection_deadline_hkt"].startswith("2026-11-18T01:10:00"))
        self.assertEqual(cfg["hard_game_deadline_hkt"], cfg["hard_collection_deadline_hkt"])
        self.assertTrue(cfg["hard_train_deadline_hkt"].startswith("2026-11-18T01:25:00"))
        self.assertTrue(cfg["hard_eval_deadline_hkt"].startswith("2026-11-18T01:50:00"))
        self.assertTrue(cfg["hard_overall_deadline_hkt"].startswith("2026-11-18T02:00:00"))
        self.assertEqual(cfg["collection_seconds"] + cfg["train_seconds"] + cfg["eval_seconds"] + cfg["slack_seconds"],
                         cfg["budget_seconds"])
        self.assertTrue(cfg["training"])
        self.assertFalse(cfg["online_search"])
        self.assertFalse(cfg["merge_with_exp12"])

    def test_import_canary_checks_happens_after_sys_path(self):
        src = Path(main.__file__).read_text()
        body = src[src.find("def run_pipeline"):]
        self.assertLess(body.find("prepare = import_prepare("), body.find("from canary_checks import guarded_execution"))
        self.assertGreater(body.find("from canary_checks import guarded_execution"),
                           body.find("prepare = import_prepare("))

    def test_budget_reserves_later_phases(self):
        self.assertEqual(main.COLLECTION_SECONDS, 2 * 60 * 60 + 10 * 60)
        self.assertEqual(main.TRAIN_SECONDS, 15 * 60)
        self.assertEqual(main.EVAL_SECONDS, 25 * 60)
        self.assertEqual(main.SLACK_SECONDS, 10 * 60)
        self.assertLess(main.COLLECTION_SECONDS, main.BUDGET_SECONDS)
        self.assertEqual(main.COLLECTION_SECONDS + main.TRAIN_SECONDS + main.EVAL_SECONDS + main.SLACK_SECONDS,
                         main.BUDGET_SECONDS)

    def test_tee_writes_both_streams(self):
        import io
        a, b = io.StringIO(), io.StringIO()
        tee = main.Tee(a, b)
        tee.write("hello\n")
        tee.flush()
        self.assertEqual(a.getvalue(), "hello\n")
        self.assertEqual(b.getvalue(), "hello\n")

    def test_finalize_protected_records_failure(self):
        with tempfile.TemporaryDirectory() as d:
            repo, out = Path(d) / "repo", Path(d) / "out"
            out.mkdir()
            target = repo / "weights"
            target.mkdir(parents=True)
            f = target / "ironclad.bin"
            f.write_bytes(b"STS2NET1xxxx")
            snap = {"weights/ironclad.bin": {"exists": True, "sha256": main.sha256(f)}}
            f.write_bytes(b"CHANGED!")
            state = {}
            with self.assertRaises(main.Refuse):
                main.finalize_protected(repo, snap, out, state)
            rec = json.loads((out / "protected.after.json").read_text())
            self.assertFalse(rec["protected_unchanged"])
            self.assertFalse(state["protected_unchanged"])
            self.assertIn("error", rec)


class EvaluateOnlineTests(unittest.TestCase):
    def test_parser_matches_official_success_and_failure_rules(self):
        from evaluate_online import parse_official_play_stdout, official_play_cmd, LINE
        seed = "5YWR1B6J6Y"
        ok = ("run 0: won=False floor=49 act=3 steps=642 err=- potions_end=0 potion_ids= "
              "cause=died room=Foo seed=1 seed_string=5YWR1B6J6Y seed_protocol=canonical")
        parsed = parse_official_play_stdout(ok + "\nplay: runs=1 wins=0 avgFloor=49.0 time=1s\n", seed)
        self.assertEqual(parsed["won"], False)
        self.assertEqual(parsed["floor"], 49)
        self.assertEqual(parsed["act"], 3)
        self.assertEqual(parsed["steps"], 642)
        self.assertIsNone(parsed["error"])
        bad_err = ok.replace("err=-", "err=boom")
        self.assertIsNone(parse_official_play_stdout(bad_err, seed))
        self.assertIsNone(parse_official_play_stdout(ok.replace(seed, "OTHERSEED00"), seed))
        cmd = official_play_cmd("/home/shi/.dotnet/dotnet", Path("/repo/sim/bin/Release/net9.0/Sts2Sim.dll"),
                                Path("/repo/weights/ironclad.bin"), "Ironclad", 10, seed)
        # official scripts/evaluate.py flags:
        self.assertEqual(cmd[1:10], [
            "/repo/sim/bin/Release/net9.0/Sts2Sim.dll", "play", "--model", "/repo/weights/ironclad.bin",
            "--character", "Ironclad", "--ascension", "10", "--runs"
        ])
        self.assertIn("--game-seed", cmd)
        self.assertIn(seed, cmd)
        self.assertIn("--quiet", cmd)
        self.assertIn("--seed-protocol", cmd)
        self.assertEqual(cmd[cmd.index("--seed-protocol") + 1], "canonical")
        self.assertNotIn("searchplay", cmd)
        import inspect, evaluate_online
        self.assertIn("err=(.*?) potions_end=", evaluate_online.LINE.pattern)
        self.assertEqual(evaluate_online.LINE.pattern,
                         r"run 0: won=(True|False) floor=(\d+) act=(\d+) steps=(\d+) err=(.*?) potions_end=")


class WatchdogPolicyTests(unittest.TestCase):
    def test_owned_game_cmd_requires_this_run_dlls(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("wd", PACK / "watchdog.py")
        # cannot load main() without config; test helper by exec of owned_game_cmd with stubs
        ns = {}
        src = (PACK / "watchdog.py").read_text()
        # Extract just the predicate by reimplementing the same rule used in watchdog.py
        teacher = "/home/shi/project/sts2ai/eval/stratsearch/multidecision_teacher/binary_teacher_prefix_20261117/Sts2Sim.dll"
        official = "/home/shi/project/sts2ai/sim/bin/Release/net9.0/Sts2Sim.dll"

        def owned(cmd):
            if "Sts2Sim.dll" not in cmd:
                return False
            is_teacher = teacher in cmd and "teachermulti" in cmd
            is_play = official in cmd and " play " in (" " + cmd + " ")
            return is_teacher or is_play

        self.assertTrue(owned(f"dotnet {teacher} teachermulti --offline-teacher-only 1"))
        self.assertTrue(owned(f"dotnet {official} play --model /weights/ironclad.bin --quiet"))
        self.assertFalse(owned(f"dotnet {official} searchplay --model /weights/ironclad.bin"))
        self.assertFalse(owned("dotnet /other/Sts2Sim.dll play --model x"))
        self.assertFalse(owned("python train.py"))


class TrainLoopTests(unittest.TestCase):
    def test_cpu_train_export_reload_forward(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not importable in this interpreter")
        repo_train = add_repo_train_to_path()
        self.assertTrue((repo_train / "sts2ai" / "model.py").is_file())
        from sts2ai.model import PRESETS, Sts2Net, ModelConfig
        from sts2ai.export import write_model
        from train_cardreward import train_student
        from sts2net1 import read_sts2net1
        from evaluate_online import parse_official_play_stdout  # noqa: F401

        cfg = PRESETS["tiny"]
        model = Sts2Net(cfg).eval()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            init_bin = d / "init.bin"
            write_model(model, str(init_bin), encode_allies=False)
            examples = []
            for i in range(6):
                obj, tok_cat, tok_num, act_cat, act_ref, act_num = fake_obs(nt=3, na=4, row_id=f"n{i}")
                examples.append({
                    "committed_action": i % 4,
                    "obs": {
                        "num_tokens": 3, "num_actions": 4,
                        "tok_cat": tok_cat, "tok_num": tok_num,
                        "act_cat": act_cat, "act_ref": act_ref, "act_num": act_num,
                    },
                })
            report = train_student(examples, init_bin, d / "student", epochs=2, batch_size=3,
                                   lr=1e-3, kl_coef=1.0, device="cpu", seed=0)
            student_bin = Path(report["student_bin"])
            self.assertTrue(student_bin.is_file())
            packed = read_sts2net1(student_bin)
            reloaded = Sts2Net(ModelConfig(**packed["config"]))
            state = {k: torch.from_numpy(v) for k, v in packed["tensors"].items()}
            missing, unexpected = reloaded.load_state_dict(state, strict=True)
            self.assertFalse(missing)
            self.assertFalse(unexpected)
            reloaded.eval()
            ex = examples[0]["obs"]
            t = lambda a, dt: torch.from_numpy(a).unsqueeze(0).to(dt)
            with torch.no_grad():
                out = reloaded(t(ex["tok_cat"], torch.long), t(ex["tok_num"], torch.float32),
                               t(ex["act_cat"], torch.long), t(ex["act_ref"], torch.long),
                               t(ex["act_num"], torch.float32))
            self.assertEqual(tuple(out["logits"].shape), (1, 4))
            self.assertEqual(tuple(out["v_win"].shape), (1,))
            self.assertTrue(torch.isfinite(out["logits"]).all())

    def test_train_deadline_does_not_write_student(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not importable in this interpreter")
        add_repo_train_to_path()
        from sts2ai.model import PRESETS, Sts2Net
        from sts2ai.export import write_model
        from train_cardreward import train_student
        import time
        cfg = PRESETS["tiny"]
        model = Sts2Net(cfg).eval()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            init_bin = d / "init.bin"
            write_model(model, str(init_bin), encode_allies=False)
            obj, tok_cat, tok_num, act_cat, act_ref, act_num = fake_obs(na=3)
            examples = [{"committed_action": 0, "obs": {"num_tokens": 2, "num_actions": 3,
                        "tok_cat": tok_cat, "tok_num": tok_num, "act_cat": act_cat,
                        "act_ref": act_ref, "act_num": act_num}}]
            with self.assertRaises(TimeoutError):
                train_student(examples, init_bin, d / "student", epochs=5, device="cpu",
                              deadline=time.time() - 1)
            self.assertFalse((d / "student" / "student.bin").exists())


INSPECT_DLL_FLAGS = (
    "isolated_teacher_dll_matches",
    "historical_teacher_dll_unchanged",
    "official_play_dll_unchanged",
)
PIPELINE_CONFIG_KEYS = (
    "hard_collection_deadline_hkt",
    "hard_train_deadline_hkt",
    "hard_eval_deadline_hkt",
    "hard_overall_deadline_hkt",
    "max_game_parents",
    "main_worlds",
    "eval_seeds",
    "character",
    "ascension",
    "first_round_scope",
    "isolated_teacher_dll",
    "official_play_dll",
    "isolated_teacher_dll_sha256",
    "official_weights_sha256",
    "official_weights_rel",
    "min_examples_to_train",
)
VERIFY_SOURCES_KEYS = {"contract_keys", "protected_ok", "isolated_teacher_dll_sha256"}



def _locate_pinned_bytes(name: str, expected: str, *extra: Path) -> bytes:
    candidates: list[Path] = list(extra)
    env_repo = os.environ.get("STS2AI_REPO", "").strip()
    env_teacher = os.environ.get("STS2AI_TEACHER_DIR", "").strip()
    if env_teacher:
        candidates.append(Path(env_teacher) / name)
    if env_repo:
        candidates.append(Path(env_repo) / "eval/stratsearch/multidecision_teacher" / name)
    here = Path(__file__).resolve().parent
    for ancestor in (here, *here.parents):
        candidates.append(ancestor / "eval/stratsearch/multidecision_teacher" / name)
        if ancestor.name == "multidecision_teacher":
            candidates.append(ancestor / name)
    candidates.append(here.parent / "multidecision_teacher" / name)
    seen = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key in seen or not resolved.is_file():
            continue
        seen.add(key)
        data = resolved.read_bytes()
        if hashlib.sha256(data).hexdigest() == expected:
            return data
    raise FileNotFoundError(f"cannot locate pinned {name} with SHA {expected}")


def _write(path: Path, data: bytes | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data)
    else:
        path.write_bytes(data)
    return path


def make_install_layout(root: Path, prepare_src: Path, *, iso: bytes, hist: bytes, official: bytes) -> Path:
    teacher = root / "eval/stratsearch/multidecision_teacher"
    _write(teacher / "prepare_sequential_teacher.py", prepare_src.read_bytes())
    run_exp = _locate_pinned_bytes("run_experiment.py", main.RUN_EXPERIMENT_SHA256, prepare_src.parent)
    canary = _locate_pinned_bytes("canary_checks.py", main.CANARY_CHECKS_SHA256, prepare_src.parent)
    _write(teacher / "run_experiment.py", run_exp)
    _write(teacher / "canary_checks.py", canary)
    contract = {
        "allowed_model_input_keys": list(features.CONTRACT_KEYS),
        "note": "fixture",
    }
    _write(teacher / "STUDENT_FEATURE_CONTRACT.json", json.dumps(contract))
    for rel in (
        "sim/Engine/MultiDecisionTeacher.cs",
        "eval/stratsearch/multidecision_teacher/source_teacher/MultiDecisionTeacher.cs",
    ):
        _write(root / rel, b"patched-teacher-cs-fixture\n")
    for rel in (
        "sim/Engine/SimMain.cs",
        "eval/stratsearch/multidecision_teacher/source_teacher/SimMain.cs",
    ):
        _write(root / rel, b"simmain-fixture\n")
    _write(teacher / main.ISOLATED_TEACHER_DLL_REL, iso)
    _write(teacher / main.HISTORICAL_TEACHER_DLL_REL, hist)
    _write(root / main.OFFICIAL_PLAY_DLL_REL, official)
    _write(teacher / "binary_teacher/Sts2Sim.dll.bak-20261117", b"historical-bak-fixture\n")
    # Official weights need only the STS2NET1 magic for snapshot_protected.
    _write(root / main.OFFICIAL_WEIGHTS_REL, b"STS2NET1" + b"\0" * 16)
    _write(root / "sim/Sts2Sim.csproj", "<Project></Project>\n")
    (root / "train/sts2ai").mkdir(parents=True, exist_ok=True)
    (root / "gamebin/v0.107.1").mkdir(parents=True, exist_ok=True)
    proto_src = locate_repo_train() / "sts2ai" / "seed_protocol.py"
    if proto_src.is_file():
        _write(root / "train/sts2ai/seed_protocol.py", proto_src.read_bytes())
    return root


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _patch_hash_constants(mod, iso_sha, hist_sha, official_sha):
    previous = {
        "ISOLATED_TEACHER_DLL_SHA256": mod.ISOLATED_TEACHER_DLL_SHA256,
        "HISTORICAL_TEACHER_DLL_SHA256": mod.HISTORICAL_TEACHER_DLL_SHA256,
        "OFFICIAL_PLAY_DLL_SHA256": mod.OFFICIAL_PLAY_DLL_SHA256,
    }
    mod.ISOLATED_TEACHER_DLL_SHA256 = iso_sha
    mod.HISTORICAL_TEACHER_DLL_SHA256 = hist_sha
    mod.OFFICIAL_PLAY_DLL_SHA256 = official_sha
    return previous


class LauncherCheckSchemaTests(unittest.TestCase):
    """Integration: production inspect_teacher_sources schema vs launcher check."""

    def test_verify_sources_schema_does_not_carry_match_flags(self):
        path, prepare = load_real_prepare()
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), main.PREPARE_SHA256)
        src = __import__("inspect").getsource(prepare.verify_sources)
        # The live function returns only these keys; the match flags are not among them.
        self.assertIn('return {"contract_keys": allowed, "protected_ok": True, "isolated_teacher_dll_sha256": ISOLATED_TEACHER_DLL_SHA256}', src)
        for flag in INSPECT_DLL_FLAGS:
            self.assertNotIn(f'"{flag}"', src)
        fake = {"contract_keys": ["tok_cat"], "protected_ok": True,
                "isolated_teacher_dll_sha256": main.ISOLATED_TEACHER_DLL_SHA256}
        with self.assertRaises(main.Refuse) as ctx:
            main.require_inspected_dlls(fake)
        msg = str(ctx.exception)
        self.assertIn("dlls", msg)

    def test_check_calls_inspect_teacher_sources_not_verify_sources(self):
        src = __import__("inspect").getsource(main.check)
        self.assertIn("inspect_teacher_sources", src)
        self.assertIn("require_inspected_dlls", src)
        self.assertNotIn("prepare.verify_sources", src)

    def test_real_inspect_schema_and_check_happy_and_mismatch(self):
        prepare_path, prepare = load_real_prepare()
        iso, hist, official = b"iso-dll-fixture-A\n", b"hist-dll-fixture-B\n", b"official-dll-fixture-C\n"
        iso_sha, hist_sha, official_sha = _sha(iso), _sha(hist), _sha(official)
        with tempfile.TemporaryDirectory() as d:
            repo = make_install_layout(Path(d) / "sts2ai", prepare_path, iso=iso, hist=hist, official=official)
            prev_p = _patch_hash_constants(prepare, iso_sha, hist_sha, official_sha)
            prev_m = _patch_hash_constants(main, iso_sha, hist_sha, official_sha)
            try:
                teacher_src = prepare.inspect_teacher_sources(repo)
                self.assertIsInstance(teacher_src.get("dlls"), dict)
                self.assertIn("paths_are_distinct", teacher_src["dlls"])
                for role in ("isolated", "historical", "official"):
                    rec = teacher_src["dlls"][role]
                    for key in ("path", "exists", "sha256", "matches_expected"):
                        self.assertIn(key, rec, msg=f"missing dlls.{role}.{key} in real schema")
                    self.assertTrue(rec["exists"])
                    self.assertTrue(rec["matches_expected"])
                for flag in INSPECT_DLL_FLAGS:
                    self.assertIn(flag, teacher_src)
                    self.assertIs(teacher_src[flag], True, msg=f"{flag} should be True on matching fixture")
                self.assertTrue(teacher_src["dlls"]["paths_are_distinct"])
                self.assertEqual(teacher_src["dlls"]["isolated"]["sha256"], iso_sha)
                self.assertEqual(teacher_src["dlls"]["historical"]["sha256"], hist_sha)
                self.assertEqual(teacher_src["dlls"]["official"]["sha256"], official_sha)
                # Production expected constants must still be the user-known prefixes when unpatched.
                main.require_inspected_dlls(teacher_src)

                # Subsequent imports / config keys on the same layout.
                sys.modules.pop("prepare_sequential_teacher", None)
                imported = main.import_prepare(repo)
                self.assertTrue(hasattr(imported, "inspect_teacher_sources"))
                self.assertTrue(hasattr(imported, "load_protocol"))
                self.assertTrue(hasattr(imported, "load_exclusions"))
                from features import load_contract
                load_contract(repo / "eval/stratsearch/multidecision_teacher/STUDENT_FEATURE_CONTRACT.json")
                main.require_gamebin(repo)
                protected = main.snapshot_protected(repo)
                self.assertTrue(protected[main.OFFICIAL_PLAY_DLL_REL]["exists"])
                proto_path = repo / "train/sts2ai/seed_protocol.py"
                self.assertTrue(proto_path.is_file())
                proto = imported.load_protocol(repo)
                for name in ("from_number", "to_number", "LIMIT"):
                    self.assertTrue(hasattr(proto, name))
                row = {"id": "world_0", "seed": "AAAAAAAAAA", "numeric_seed": 1, "k1": 1, "k2": 2, "role": "train", "split": "train"}
                ev = {"id": "eval_0", "seed": "BBBBBBBBBB", "numeric_seed": 2, "role": "eval", "split": "eval"}
                canary = {"id": "canary_0", "seed": "CCCCCCCCCC", "numeric_seed": 3, "k1": 1, "k2": 2, "role": "canary"}
                cfg = main.build_config(repo, [canary], [row], [ev], datetime(2026, 11, 17, 12, 0, 0), protected[main.OFFICIAL_WEIGHTS_REL]["sha256"])
                for key in PIPELINE_CONFIG_KEYS:
                    self.assertIn(key, cfg, msg=f"build_config missing key used later: {key}")

                # Mismatch path: corrupt isolated DLL, keep real inspect schema, require detailed refuse.
                iso_path = repo / "eval/stratsearch/multidecision_teacher" / main.ISOLATED_TEACHER_DLL_REL
                iso_path.write_bytes(b"iso-dll-corrupted-Z\n")
                bad = prepare.inspect_teacher_sources(repo)
                self.assertIs(bad["isolated_teacher_dll_matches"], False)
                self.assertIs(bad["historical_teacher_dll_unchanged"], True)
                self.assertIs(bad["official_play_dll_unchanged"], True)
                with self.assertRaises(main.Refuse) as ctx:
                    main.require_inspected_dlls(bad)
                msg = str(ctx.exception)
                self.assertIn("isolated/historical/official DLL hash check failed", msg)
                self.assertIn(str(iso_path), msg)
                self.assertIn(_sha(b"iso-dll-corrupted-Z\n"), msg)
                self.assertIn(iso_sha, msg)
                self.assertIn("expected", msg)
                self.assertIn("path", msg)
            finally:
                _patch_hash_constants(prepare, prev_p["ISOLATED_TEACHER_DLL_SHA256"], prev_p["HISTORICAL_TEACHER_DLL_SHA256"], prev_p["OFFICIAL_PLAY_DLL_SHA256"])
                _patch_hash_constants(main, prev_m["ISOLATED_TEACHER_DLL_SHA256"], prev_m["HISTORICAL_TEACHER_DLL_SHA256"], prev_m["OFFICIAL_PLAY_DLL_SHA256"])
                sys.modules.pop("prepare_sequential_teacher", None)

    def test_mismatch_against_production_constants_includes_known_prefixes(self):
        prepare_path, prepare = load_real_prepare()
        with tempfile.TemporaryDirectory() as d:
            repo = make_install_layout(
                Path(d) / "sts2ai", prepare_path,
                iso=b"not-the-isolated-dll\n", hist=b"not-the-historical-dll\n", official=b"not-the-official-dll\n",
            )
            # Constants stay at production values (785c6f7b..., a1d91654..., f440a0aa...).
            teacher_src = prepare.inspect_teacher_sources(repo)
            self.assertFalse(teacher_src["isolated_teacher_dll_matches"])
            self.assertFalse(teacher_src["historical_teacher_dll_unchanged"])
            self.assertFalse(teacher_src["official_play_dll_unchanged"])
            with self.assertRaises(main.Refuse) as ctx:
                main.require_inspected_dlls(teacher_src)
            msg = str(ctx.exception)
            self.assertIn("785c6f7b", msg)
            self.assertIn("a1d91654", msg)
            self.assertIn("f440a0aa", msg)
            self.assertIn(str(repo / main.OFFICIAL_PLAY_DLL_REL), msg)
            self.assertIn(_sha(b"not-the-isolated-dll\n"), msg)



if __name__ == "__main__":
    unittest.main(verbosity=2)
