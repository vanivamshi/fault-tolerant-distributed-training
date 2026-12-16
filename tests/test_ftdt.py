import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ftdt.checkpoint import CheckpointManager, capture_rng, restore_rng, state_hash  # noqa: E402
from ftdt.data import ResumableSampler, rank_slice  # noqa: E402
from ftdt.faults import _claim, parse  # noqa: E402


class SamplerTest(unittest.TestCase):
    def test_resume_continues_same_sequence(self):
        a = ResumableSampler(1000, 64, seed=3)
        ref = [a.next_global_batch() for _ in range(40)]       # crosses epoch boundaries
        b = ResumableSampler(1000, 64, seed=3)
        for _ in range(17):
            b.next_global_batch()
        c = ResumableSampler(1000, 64, seed=3)
        c.load_state_dict(b.state_dict())
        for i in range(17, 40):
            self.assertTrue(torch.equal(c.next_global_batch(), ref[i]))

    def test_rank_slices_cover_global_batch_for_any_world_size(self):
        g = ResumableSampler(1000, 64, seed=0).next_global_batch()
        for world in (1, 2, 4, 8):
            parts = torch.cat([rank_slice(g, r, world) for r in range(world)])
            self.assertTrue(torch.equal(parts, g))

    def test_rejects_state_from_other_dataset(self):
        s = ResumableSampler(1000, 64, seed=0)
        with self.assertRaises(ValueError):
            s.load_state_dict(ResumableSampler(999, 64, seed=0).state_dict())


class RngTest(unittest.TestCase):
    def test_capture_restore(self):
        random.seed(1); np.random.seed(1); torch.manual_seed(1)
        st = capture_rng()
        a = (random.random(), np.random.random(), torch.rand(3))
        restore_rng(st)
        b = (random.random(), np.random.random(), torch.rand(3))
        self.assertEqual(a[0], b[0]); self.assertEqual(a[1], b[1])
        self.assertTrue(torch.equal(a[2], b[2]))


class HashTest(unittest.TestCase):
    def test_detects_single_bit_change_and_handles_scalars(self):
        sd = {"w": torch.ones(4), "step": torch.tensor(3.0), "nested": {"m": torch.zeros(2)}}
        h = state_hash(sd)
        sd["w"][2] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
        self.assertNotEqual(h, state_hash(sd))


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "ckpt"
        self.mgr = CheckpointManager(self.root, keep=3)

    def tearDown(self):
        self.tmp.cleanup()

    def _save(self, step):
        self.mgr.save(step, {"step": step, "w": torch.full((10,), float(step))}, {"rng": capture_rng()})

    def test_keeps_last_k(self):
        for s in (10, 20, 30, 40):
            self._save(s)
        self.assertEqual([p.name for p in self.mgr.complete_dirs()],
                         ["step_00000040", "step_00000030", "step_00000020"])

    def test_corrupt_latest_falls_back(self):
        for s in (10, 20):
            self._save(s)
        f = self.root / "step_00000020" / "shared.pt"
        f.write_bytes(f.read_bytes()[:-7])
        path, rejected = self.mgr.find_latest_valid()
        self.assertEqual(path.name, "step_00000010")
        self.assertIn("checksum", rejected[0]["reason"])
        shared, per_rank = self.mgr.load(path)
        self.assertEqual(shared["step"], 10)
        self.assertIsNotNone(per_rank)

    def test_partial_checkpoints_are_ignored(self):
        self._save(10)
        (self.root / "step_00000020.tmp").mkdir()                      # crash mid-save
        incomplete = self.root / "step_00000030"
        incomplete.mkdir()
        (incomplete / "shared.pt").write_bytes(b"x")                   # no manifest
        path, rejected = self.mgr.find_latest_valid()
        self.assertEqual(path.name, "step_00000010")
        self.assertEqual(rejected[0]["path"], "step_00000030")

    def test_world_size_change_drops_per_rank_state(self):
        self._save(10)
        other = CheckpointManager(self.root, rank=0, world=2)
        _, per_rank = other.load(other.find_latest_valid()[0])
        self.assertIsNone(per_rank)


class FaultTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse("kill_rank@230:3, preempt@120"),
                         [("kill_rank", 230, 3), ("preempt", 120, 0)])

    def test_fault_fires_once(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(_claim(Path(d), "kill_rank", 5))
            self.assertFalse(_claim(Path(d), "kill_rank", 5))


class EndToEndTest(unittest.TestCase):
    """Single process: SIGKILL at step 27, resume from the step-20 checkpoint, and get
    bit-identical weights and losses to an uninterrupted run."""

    def run_train(self, run_dir, faults=""):
        env = dict(os.environ, FT_FAULTS=faults, OMP_NUM_THREADS="1")
        env.pop("WORLD_SIZE", None)
        return subprocess.run([sys.executable, "-m", "ftdt.train", "--run-dir", str(run_dir),
                               "--steps", "40", "--ckpt-every", "10", "--n-seq", "2000",
                               "--warmup", "5"], cwd=ROOT, env=env, capture_output=True)

    def test_crash_and_resume_is_bitwise_identical(self):
        with tempfile.TemporaryDirectory() as d:
            ref, run = Path(d) / "ref", Path(d) / "run"
            self.assertEqual(self.run_train(ref).returncode, 0)
            self.assertEqual(self.run_train(run, "kill_rank@27:0").returncode, -9)
            self.assertFalse((run / "DONE").exists())
            self.assertEqual(self.run_train(run, "kill_rank@27:0").returncode, 0)
            a = json.loads((ref / "final.json").read_text())
            b = json.loads((run / "final.json").read_text())
            self.assertEqual(a["model_sha256"], b["model_sha256"])
            self.assertEqual(a["optim_sha256"], b["optim_sha256"])
            starts = [json.loads(l) for l in (run / "events.jsonl").read_text().splitlines()
                      if '"start"' in l]
            self.assertEqual(starts[-1]["resumed_from"], 20)


if __name__ == "__main__":
    unittest.main()
