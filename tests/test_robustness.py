"""Setup failures are ENV_FAIL, not HARD_FAIL; dcp_overwrite reads its step from the checkpoint data."""
import tempfile
import unittest
from pathlib import Path

from ckpt_chaos import runner


def _rec(**kw) -> dict:
    base = {
        "order": 0, "label": "#1 os.mkdir:out [before]", "rc": 1, "crashed": True, "drift": False,
        "skipped": [], "incomplete_latest": False,
        "outcome": {"raised": "ChildDied", "resumed_from_step": None, "newest_complete_step": 0,
                    "weights_diff": None, "ranks_agree": True},
    }
    base.update(kw)
    return base


class EnvFail(unittest.TestCase):
    def test_a_missing_outcome_file_is_env_fail_not_hard_fail(self):
        self.assertEqual(runner._judge(_rec(outcome_missing=True)).verdict, "ENV_FAIL")

    def test_a_resume_timeout_is_env_fail(self):
        self.assertEqual(runner._judge(_rec(resume_timed_out=True)).verdict, "ENV_FAIL")

    def test_a_real_error_on_one_rank_beats_a_missing_peer_outcome(self):
        rec = _rec(outcome_missing=True, outcome={"raised": "CheckpointException", "resumed_from_step": None,
                                                   "newest_complete_step": 0, "weights_diff": None,
                                                   "ranks_agree": True})
        self.assertEqual(runner._judge(rec).verdict, "HARD_FAIL")

    def test_a_real_checkpoint_error_is_still_hard_fail(self):
        rec = _rec(outcome_missing=False, outcome={"raised": "CheckpointException", "resumed_from_step": None,
                                                    "newest_complete_step": 0, "weights_diff": None,
                                                    "ranks_agree": True})
        self.assertEqual(runner._judge(rec).verdict, "HARD_FAIL")

    def test_the_control_label_is_unchanged_for_one_control(self):
        # tests and the scoreboard match this exact label; more controls get a suffix
        self.assertTrue(runner._judge(_rec(label="no crash (control)", rc=0,
                                           outcome={"raised": None, "resumed_from_step": 10,
                                                    "newest_complete_step": 10, "weights_diff": 0.0,
                                                    "ranks_agree": True})).label.startswith("no crash"))


class DcpOverwriteNewest(unittest.TestCase):
    def test_newest_step_is_read_from_the_checkpoint(self):
        try:
            import torch
            import torch.distributed.checkpoint as dcp
        except ImportError:
            self.skipTest("torch not installed")
        d = Path(tempfile.mkdtemp())
        ck = d / "checkpoint-latest"
        dcp.save({"step": torch.tensor(10), "w": torch.ones(4)}, checkpoint_id=str(ck), no_dist=True)
        healthy = runner._profile(ck)
        self.assertEqual(runner._dcp_latest_newest(d, healthy), 10)
        (ck / ".metadata").unlink()  # an incomplete folder counts as nothing
        self.assertEqual(runner._dcp_latest_newest(d, healthy), 0)

    def test_stale_metadata_older_than_shards_is_not_complete(self):
        """Codex P2 on #46: a crash mid-overwrite leaves step 5's non-empty .metadata beside newer shards."""
        import os
        try:
            import torch
            import torch.distributed.checkpoint as dcp
        except ImportError:
            self.skipTest("torch not installed")
        d = Path(tempfile.mkdtemp())
        ck = d / "checkpoint-latest"
        dcp.save({"step": torch.tensor(5), "w": torch.zeros(4)}, checkpoint_id=str(ck), no_dist=True)
        old_meta = d / "old_metadata"
        old_meta.write_bytes((ck / ".metadata").read_bytes())
        os.utime(old_meta, ns=(1_000_000_000, 1_000_000_000))  # clearly older than anything written next
        dcp.save({"step": torch.tensor(10), "w": torch.ones(4)}, checkpoint_id=str(ck), no_dist=True)
        healthy = runner._profile(ck)
        self.assertEqual(runner._dcp_latest_newest(d, healthy), 10)
        # a crash after the shards were rewritten but before the new metadata: old metadata, new shards
        (ck / ".metadata").write_bytes(old_meta.read_bytes())
        os.utime(ck / ".metadata", ns=(1_000_000_000, 1_000_000_000))
        for shard in ck.glob("*.distcp"):
            os.utime(shard, ns=(2_000_000_000, 2_000_000_000))
        self.assertEqual(runner._dcp_latest_newest(d, healthy), 0)


class MetadataSize(unittest.TestCase):
    """A DCP .metadata file is pickled; its size differs between runs, so size must not decide completeness."""

    def test_complete_checkpoint_with_different_metadata_size_is_complete(self):
        import shutil
        d = Path(tempfile.mkdtemp())
        healthy_dir, got = d / "healthy", d / "got"
        healthy_dir.mkdir(); got.mkdir()
        for name, data in {"__0_0.distcp": b"x" * 100, "__1_0.distcp": b"y" * 80, ".metadata": b"m" * 50}.items():
            (healthy_dir / name).write_bytes(data)
            (got / name).write_bytes(data)
        (got / ".metadata").write_bytes(b"m" * 61)  # same content kind, different size
        healthy = runner._profile(healthy_dir)
        self.assertTrue(runner._is_complete(got, healthy))
        (got / ".metadata").write_bytes(b"")  # an empty metadata file is not complete
        self.assertFalse(runner._is_complete(got, healthy))
        (got / ".metadata").unlink()  # a missing one is not complete either
        self.assertFalse(runner._is_complete(got, healthy))


class OldRecords(unittest.TestCase):
    """#40: result.json files written before outcome_missing existed must still be judged correctly."""

    def test_old_record_with_childdied_outcome_is_env_fail(self):
        old = {"label": "#1 x", "rc": 1, "crashed": True, "drift": 0, "skipped": [],
               "outcome": {"raised": "ChildDied", "resumed_from_step": None, "newest_complete_step": 0,
                           "weights_diff": None, "ranks_agree": True}}
        self.assertEqual(runner._judge(old).verdict, "ENV_FAIL")

    def test_scoreboard_also_reads_old_records_as_env_fail(self):
        import json
        from ckpt_chaos.scoreboard import summarize
        old = {"label": "#1 x", "rc": 1, "crashed": True, "drift": 0, "skipped": [],
               "outcome": {"raised": "ChildDied", "resumed_from_step": None, "newest_complete_step": 0,
                           "weights_diff": None, "ranks_agree": True}}
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "pt_0").mkdir()
            (d / "pt_0" / "result.json").write_text(json.dumps(old), encoding="utf-8")
            self.assertEqual(summarize(d)["counts"]["ENV_FAIL"], 1)


class ScoreboardGate(unittest.TestCase):
    """Codex P2 review: ENV_FAIL must fail the bench exit, and a control counts only when its resume passes."""

    def _rec(self, d, i, label, rc, outcome, **extra):
        import json
        p = d / f"pt_{i}"
        p.mkdir()
        rec = {"label": label, "rc": rc, "outcome": outcome, "crashed": 0, "drift": 0, "order": i, **extra}
        (p / "result.json").write_text(json.dumps(rec), encoding="utf-8")

    OK = {"raised": None, "resumed_from_step": 10, "newest_complete_step": 10, "weights_diff": 0.0, "ranks_agree": True}

    def test_env_fail_is_in_the_default_exit_gate(self):
        from ckpt_chaos.cli import DEFAULT_FAIL_ON
        self.assertIn("ENV_FAIL", DEFAULT_FAIL_ON.split(","))

    def test_control_counts_only_when_its_resume_passes(self):
        from ckpt_chaos.scoreboard import summarize
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self._rec(d, 0, "no crash (control)", 0, self.OK)  # passes
            bad = dict(self.OK, weights_diff=1.0)  # training exited 0, resume diverged
            self._rec(d, 1, "no crash (control 2)", 0, bad)
            s = summarize(d)
            self.assertEqual(s["controls"], "1/2")
            self.assertEqual(s["counts"]["CONTROL_FAIL"], 1)

    def test_env_fail_control_is_not_a_pass(self):
        from ckpt_chaos.scoreboard import summarize
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self._rec(d, 0, "no crash (control)", 0, self.OK, resume_timed_out=True)
            s = summarize(d)
            self.assertEqual(s["controls"], "0/1")
            self.assertEqual(s["counts"]["ENV_FAIL"], 1)


if __name__ == "__main__":
    unittest.main()
