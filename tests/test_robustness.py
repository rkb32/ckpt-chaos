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


if __name__ == "__main__":
    unittest.main()
