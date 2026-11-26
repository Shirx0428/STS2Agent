"""Unit tests for pack_v3: KL fix, export guard, pairwise harvest and loss."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PACK = Path(__file__).resolve().parent
sys.path.insert(0, str(PACK))

REPO = PACK.parents[2]
sys.path.insert(0, str(REPO / "train"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from fixes import FiniteHistory, legal_action_mask, masked_kl_div  # noqa: E402
from train_pairwise import _pair_loss  # noqa: E402


class TestKlFix(unittest.TestCase):
    def test_v2_style_kl_is_nan_on_inf_pads(self):
        logits = torch.randn(3, 6)
        t_logits = torch.randn(3, 6)
        logits[:, 3:] = float("-inf")
        t_logits[:, 3:] = float("-inf")
        kl = F.kl_div(F.log_softmax(logits, -1), F.softmax(t_logits, -1), reduction="batchmean")
        self.assertTrue(torch.isnan(kl).item(), "expected the v2 defect to reproduce")

    def test_masked_kl_finite_and_matches_reference(self):
        torch.manual_seed(0)
        B, A = 3, 6
        s = torch.randn(B, A)
        t = torch.randn(B, A)
        num_actions = torch.tensor([4, 6, 2])
        legal = legal_action_mask(torch, num_actions, A)
        self.assertEqual(legal.sum().item(), 12)
        kl = masked_kl_div(F, s, t, legal)
        self.assertTrue(torch.isfinite(kl).item())
        ref = 0.0
        for b in range(B):
            sl = F.log_softmax(s[b, : num_actions[b]], -1)
            tp = F.softmax(t[b, : num_actions[b]], -1)
            ref += (tp * (tp.clamp_min(1e-12).log() - sl)).sum().item()
        ref /= B
        self.assertAlmostEqual(kl.item(), ref, places=5)

    def test_masked_kl_backward_has_no_nan(self):
        s = torch.randn(2, 5, requires_grad=True)
        t = torch.randn(2, 5)
        legal = legal_action_mask(torch, torch.tensor([3, 5]), 5)
        masked_kl_div(F, s, t, legal).backward()
        self.assertFalse(bool(torch.isnan(s.grad).any()))

    def test_masked_kl_zero_when_student_equals_official(self):
        t = torch.randn(2, 4)
        legal = legal_action_mask(torch, torch.tensor([4, 4]), 4)
        kl = masked_kl_div(F, t.clone(), t, legal)
        self.assertAlmostEqual(kl.item(), 0.0, places=6)


class TestFiniteHistory(unittest.TestCase):
    def test_refuses_nan(self):
        hist = FiniteHistory()
        with self.assertRaises(RuntimeError):
            hist.add(epoch=1, loss=float("nan"))
        hist.add(epoch=1, loss=1.5)
        self.assertEqual(hist.rows, [{"epoch": 1, "loss": 1.5}])


class TestPairLoss(unittest.TestCase):
    def _z(self, *vals):
        return torch.tensor([list(vals)], dtype=torch.float32)

    def test_winner_preferred(self):
        z = self._z(2.0, 0.0)
        z_bad = self._z(0.0, 2.0)
        mask = torch.tensor([[True, True]])
        win = torch.tensor([[1, 0]])
        greedy = torch.tensor([[False, False]])
        good, _ = _pair_loss(F, z, mask, win, greedy, tie_weight=0.1, tau=1.0)
        bad, _ = _pair_loss(F, z_bad, mask, win, greedy, tie_weight=0.1, tau=1.0)
        self.assertLess(good.item(), bad.item())
        self.assertLess(good.item(), 0.5)

    def test_tie_downweighted_vs_differring(self):
        mask = torch.tensor([[True, True]])
        greedy = torch.tensor([[True, False]])
        z = self._z(0.0, 2.0)
        tie_win = torch.tensor([[1, 1]])
        diff_win = torch.tensor([[1, 0]])
        tie, n_tie = _pair_loss(F, z, mask, tie_win, greedy, tie_weight=0.1, tau=1.0)
        diff, n_diff = _pair_loss(F, z, mask, diff_win, greedy, tie_weight=0.1, tau=1.0)
        self.assertAlmostEqual(n_tie, 1.0)
        self.assertAlmostEqual(n_diff, 1.0)
        # both losses push toward slot 0 with the same softplus value; weight differs
        self.assertAlmostEqual(tie.item(), 0.1 * diff.item(), places=5)

    def test_tie_with_no_greedy_signal_is_ignored(self):
        mask = torch.tensor([[True, True]])
        win = torch.tensor([[1, 1]])
        greedy = torch.tensor([[True, True]])
        loss, n_pairs = _pair_loss(F, self._z(1.0, 2.0), mask, win, greedy, tie_weight=0.1, tau=1.0)
        self.assertEqual(n_pairs, 1.0)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_pad_candidates_excluded(self):
        z = torch.tensor([[1.0, 5.0, 9.0, 7.0]])
        mask = torch.tensor([[True, True, False, False]])
        win = torch.tensor([[1, 0, 1, 0]])
        greedy = torch.tensor([[False, False, False, False]])
        loss, _ = _pair_loss(F, z, mask, win, greedy, tie_weight=0.1, tau=1.0)
        only2, _ = _pair_loss(F, z[:, :2], mask[:, :2], win[:, :2], greedy[:, :2], tie_weight=0.1, tau=1.0)
        self.assertAlmostEqual(loss.item(), only2.item(), places=6)


class TestHarvestGroups(unittest.TestCase):
    def _write_obs(self, path: Path, na=4):
        import base64
        import numpy as np
        nt = 5
        tok_num = np.zeros((nt, 32), dtype="<f4")
        act_num = np.zeros((na, 8), dtype="<f4")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "num_tokens": nt, "num_actions": na,
            "tok_cat": [[0] * 5 for _ in range(nt)],
            "tok_num_f32_le_b64": base64.b64encode(tok_num.tobytes()).decode(),
            "act_cat": [[0] * 3 for _ in range(na)],
            "act_ref": [[0, 1]] * na,
            "act_num_f32_le_b64": base64.b64encode(act_num.tobytes()).decode(),
        }))

    def test_harvest_filters_and_keeps(self):
        import tempfile
        from pairwise_labels import harvest_groups
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            world = root / "worlds" / "world_0"
            (world).mkdir(parents=True)
            good_out = root / "runs" / "w0a"
            self._write_obs(good_out / "PUBLIC" / "node1.observation.json")
            bad_out = root / "runs" / "w0b"
            self._write_obs(bad_out / "PUBLIC" / "node2.observation.json")
            result = {
                "row": {"id": "world_0", "seed": "S1"},
                "complete": True,
                "nodes": [
                    {"eligible_ordinal": 1, "committed_action": 2, "greedy_action": 1,
                     "full_action_count": 4,
                     "evals": [
                         {"action": "1", "valid": True, "win": 0, "floor": 20, "steps": 300,
                          "greedy": True, "output": str(good_out)},
                         {"action": "2", "valid": True, "win": 1, "floor": 49, "steps": 600,
                          "greedy": False, "output": str(good_out)},
                         {"action": "0", "valid": True, "win": None, "floor": None, "steps": None,
                          "greedy": False, "output": str(good_out)},
                     ]},
                    {"eligible_ordinal": 2, "committed_action": 0, "greedy_action": 0,
                     "full_action_count": 4,
                     "evals": [
                         {"action": "0", "valid": True, "win": 0, "floor": 10, "steps": 100,
                          "greedy": True, "output": str(bad_out)},
                     ]},
                ],
            }
            (world / "result.json").write_text(json.dumps(result))
            bundle = harvest_groups(root)
            self.assertEqual(bundle["n_groups"], 1)
            g = bundle["groups"][0]
            self.assertEqual(len(g["candidates"]), 2)  # win=None candidate dropped
            self.assertEqual(bundle["n_outcome_pairs"], 1)
            self.assertEqual(g["committed_action"], 2)
            self.assertTrue(g["changed_from_greedy"])


class TestTrainSmoke(unittest.TestCase):
    def test_one_epoch_on_real_weights_cpu(self):
        if not (REPO / "weights" / "ironclad.bin").is_file():
            self.skipTest("official weights not present")
        import numpy as np
        from pairwise_labels import harvest_groups
        collection = REPO / "eval" / "stratsearch" / "sequential_teacher_train_v2"
        if not (collection / "worlds").is_dir():
            self.skipTest("v2 collection not present")
        bundle = harvest_groups(collection)
        self.assertGreaterEqual(bundle["n_groups"], 80)
        from train_pairwise import train_pairwise
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            report = train_pairwise(bundle["groups"][:32], REPO / "weights" / "ironclad.bin",
                                    Path(td), epochs=1, device="cpu", batch_size=8)
            self.assertEqual(report["exported_epoch"], 1)
            for row in report["history"]:
                for key in ("ce", "pair", "kl", "loss"):
                    self.assertTrue(torch.tensor(row[key]).isfinite().item(), f"{key} not finite")
            self.assertTrue((Path(td) / "student.bin").is_file())


class TestPatches(unittest.TestCase):
    def test_router_spec(self):
        from mixed_play_patch_v3 import parse_student_decisions, select_policy_net
        self.assertEqual(parse_student_decisions("CardReward, Shop"), ["CardReward", "Shop"])
        with self.assertRaises(Exception):
            parse_student_decisions("Combat")
        self.assertEqual(select_policy_net("CardReward", "CardReward,Shop", True), "student")
        self.assertEqual(select_policy_net("Combat", "CardReward,Shop", True), "official")
        self.assertEqual(select_policy_net("Shop", "CardReward,Shop", False), "official")

    def test_mixed_patch_lands_on_repo_simmain(self):
        from mixed_play_patch_v3 import PatchError, apply_mixed_play_patch_v3
        src = (REPO / "sim/Engine/SimMain.cs").read_text()
        patched = apply_mixed_play_patch_v3(src)
        for needle in ("studentDecisions", "studentRoute", "--student-model", "--student-decisions"):
            self.assertIn(needle, patched)
        self.assertNotIn('case "teachermulti"', patched)
        with self.assertRaises(PatchError):
            apply_mixed_play_patch_v3(patched)

    def test_wide_teacher_patch_lands_on_repo_source(self):
        from wide_teacher_patch import (DEFAULT_TEACHER_DECISIONS, PatchError,
                                        apply_wide_teacher_patch, parse_teacher_decisions)
        src = (REPO / "sim/Engine/MultiDecisionTeacher.cs").read_text()
        patched = apply_wide_teacher_patch(src)
        self.assertIn("teacherDecisions", patched)
        # schema string stays pinned for prepare's teacher_prefix validation
        self.assertEqual(patched.count('schema="privileged-prefix-card-node-LABEL-only-v1"'), 1)
        self.assertEqual(patched.count('schema="privileged-two-card-node-LABEL-only-v1"'), 1)
        self.assertIn("teacher_decisions=decisionsSpec", patched)
        # CardReward keeps its shape requirement; other types only need >=2 actions
        self.assertIn("bool rewardShape=d.Type!=DecisionType.CardReward", patched)
        self.assertIn(",".join(DEFAULT_TEACHER_DECISIONS), patched)
        with self.assertRaises(PatchError):
            apply_wide_teacher_patch(patched)
        self.assertIn("Map", parse_teacher_decisions("Map,Rest"))
        with self.assertRaises(PatchError):
            parse_teacher_decisions("Combat")


class TestGate(unittest.TestCase):
    def test_mcnemar_exact(self):
        from run_gate_v3 import mcnemar_exact_two_sided
        self.assertEqual(mcnemar_exact_two_sided(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact_two_sided(8, 0), 2 * 1 / 256, places=9)
        self.assertAlmostEqual(mcnemar_exact_two_sided(0, 8), 2 * 1 / 256, places=9)
        self.assertAlmostEqual(mcnemar_exact_two_sided(2, 0), 0.5, places=9)
        self.assertAlmostEqual(mcnemar_exact_two_sided(3, 3), 1.0, places=9)
        self.assertGreater(mcnemar_exact_two_sided(9, 4), 0.05)
        self.assertLess(mcnemar_exact_two_sided(10, 1), 0.05)

    def test_mixed_v3_cmd_guards(self):
        from run_gate_v3 import mixed_v3_play_cmd
        cmd = mixed_v3_play_cmd("dotnet", Path("/x/mixed.dll"), Path("/x/official.bin"),
                                Path("/x/student.bin"), "Ironclad", 10, "ABC")
        self.assertIn("--student-decisions", cmd)
        self.assertIn("CardReward", cmd[cmd.index("--student-decisions") + 1])
        self.assertEqual(cmd[cmd.index("--model") + 1], "/x/official.bin")
        self.assertEqual(cmd[cmd.index("--student-model") + 1], "/x/student.bin")

    def test_routing_regex(self):
        from run_gate_v3 import ROUTING
        line = "stats cardreward.skip=2 mixed.CardReward.student=17 mixed.other.official=333 mixed.Map.student=40 end.deck=26"
        found = {k: int(v) for k, v in ROUTING.findall(line)}
        self.assertEqual(found, {"CardReward": 17, "Map": 40})


if __name__ == "__main__":
    unittest.main(verbosity=2)
