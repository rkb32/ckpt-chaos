"""dcp_overwrite_perrank: the step is the OLDEST rank's, and any rank with stale or unreadable files means no checkpoint."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ckpt_chaos import runner


class PerRankNewest(unittest.TestCase):
    def test_rank0_step_is_read_from_its_own_files(self):
        try:
            import torch
            import torch.distributed.checkpoint as dcp
        except ImportError:
            self.skipTest("torch not installed")
        d = Path(tempfile.mkdtemp())
        ck = d / "checkpoint-latest"
        dcp.save({"step": torch.tensor(10), "w": torch.ones(4)}, checkpoint_id=str(ck), no_dist=True)
        (ck / ".metadata").rename(ck / "__0.metadata")  # a one-rank save already writes __0_0.distcp
        healthy = runner._profile(ck)
        self.assertEqual(runner._dcp_perrank_newest(d, healthy), 10)

    def test_stale_rank0_metadata_older_than_its_shard_is_zero(self):
        try:
            import torch
            import torch.distributed.checkpoint as dcp
        except ImportError:
            self.skipTest("torch not installed")
        d = Path(tempfile.mkdtemp())
        ck = d / "checkpoint-latest"
        dcp.save({"step": torch.tensor(5), "w": torch.zeros(4)}, checkpoint_id=str(ck), no_dist=True)
        (ck / ".metadata").rename(ck / "__0.metadata")
        os.utime(ck / "__0.metadata", ns=(1_000_000_000, 1_000_000_000))
        for shard in ck.glob("__0_*.distcp"):
            os.utime(shard, ns=(2_000_000_000, 2_000_000_000))  # shards rewritten after the metadata
        self.assertEqual(runner._dcp_perrank_newest(d, runner._profile(ck)), 0)

    def _two_rank_folder(self):
        d = Path(tempfile.mkdtemp())
        ck = d / "checkpoint-latest"
        ck.mkdir()
        for r in (0, 1):
            (ck / f"__{r}.metadata").write_bytes(b"x")
            (ck / f"__{r}_0.distcp").write_bytes(b"y")
        return d, ck

    def test_step_is_the_oldest_rank_when_ranks_disagree(self):
        d, ck = self._two_rank_folder()
        with mock.patch.object(runner, "_rank_step", side_effect=[10, 5]):
            self.assertEqual(runner._dcp_perrank_newest(d, runner._profile(ck)), 5)

    def test_one_unreadable_rank_means_no_checkpoint(self):
        d, ck = self._two_rank_folder()
        with mock.patch.object(runner, "_rank_step", side_effect=[10, None]):
            self.assertEqual(runner._dcp_perrank_newest(d, runner._profile(ck)), 0)


if __name__ == "__main__":
    unittest.main()
