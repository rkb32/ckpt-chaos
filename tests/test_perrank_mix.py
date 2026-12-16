"""Regression for pytorch #209829: per-rank DCP saves (use_collectives=False) can leave ranks on different steps.

Two real processes (gloo, 2 ranks) save an old value, then save a new value. Rank 0 commits its own
__0.metadata, then rank 1 dies before writing any shard. A load on both ranks should return one value.
On stock torch the ranks load different values (rank 0 the new 11, rank 1 the old 10), so this test is
marked expectedFailure. When an upstream fix lands, the test starts passing and unittest reports an
unexpected success: remove the decorator then.

Runs in about a minute: it spawns 6 short-lived processes.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.abspath(__file__)


def _child(stage: str, rank: int, port: int, ckpt: str, marker: str) -> None:
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.filesystem import FileSystemReader, FileSystemWriter

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    if stage in ("save_old", "save_new"):
        val = 10.0 if stage == "save_old" else 11.0
        state = {"w": torch.full((4,), val)}
        if stage == "save_new" and rank == 1:
            class KillBeforeShards(FileSystemWriter):
                def write_data(self, plan, planner):
                    while not os.path.exists(marker):
                        time.sleep(0.05)
                    os._exit(42)  # die before writing any shard
            writer = KillBeforeShards(ckpt)
        else:
            writer = FileSystemWriter(ckpt)
            if stage == "save_new" and rank == 0:
                _orig_finish = writer.finish

                def _finish_then_mark(metadata, results, _o=_orig_finish):
                    _o(metadata=metadata, results=results)  # rank 0 commits its own metadata
                    open(marker, "w").close()
                writer.finish = _finish_then_mark
        dcp.save(state, storage_writer=writer, use_collectives=False)
        print(json.dumps({"rank": rank, "saved": stage}), flush=True)
    else:
        state = {"w": torch.zeros(4)}
        try:
            dcp.load(state, storage_reader=FileSystemReader(ckpt))
            print(json.dumps({"rank": rank, "loaded": state["w"].tolist()}), flush=True)
        except BaseException as e:  # CheckpointException derives from BaseException
            print(json.dumps({"rank": rank, "error": type(e).__name__ + ": " + str(e)[:200]}), flush=True)


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _spawn(stage: str, rank: int, port: int, ckpt: str, marker: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, HERE, "child", stage, str(rank), str(port), ckpt, marker],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


class PerRankSameStep(unittest.TestCase):
    @unittest.expectedFailure  # pytorch #209829: stock torch leaves rank 0 on 11 and rank 1 on 10
    def test_ranks_load_the_same_value_after_rank_killed_mid_save(self):
        ckpt = tempfile.mkdtemp(prefix="perrank_mix_")
        marker = os.path.join(ckpt, "rank0_committed.marker")
        port = _free_port()  # both ranks must share one rendezvous port
        p0 = _spawn("save_old", 0, port, ckpt, marker)
        p1 = _spawn("save_old", 1, port, ckpt, marker)
        p0.communicate(timeout=180)
        p1.communicate(timeout=180)
        port = _free_port()  # shared by both ranks
        q0 = _spawn("save_new", 0, port, ckpt, marker)
        q1 = _spawn("save_new", 1, port, ckpt, marker)
        q1.communicate(timeout=180)  # rank 1 exits via os._exit(42)
        try:
            q0.communicate(timeout=60)  # rank 0 may block in distW.barrier() on the dead rank
        except subprocess.TimeoutExpired:
            q0.kill()
            q0.communicate()
        port = _free_port()  # shared by both ranks
        r0 = _spawn("load", 0, port, ckpt, marker)
        r1 = _spawn("load", 1, port, ckpt, marker)
        out0, _ = r0.communicate(timeout=180)
        out1, _ = r1.communicate(timeout=180)
        got0 = json.loads(out0.strip().splitlines()[-1])
        got1 = json.loads(out1.strip().splitlines()[-1])
        self.assertIn("loaded", got0, got0)
        self.assertIn("loaded", got1, got1)
        self.assertEqual(got0["loaded"], got1["loaded"], "ranks loaded different saves")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        _, _, stage, rank, port, ckpt, marker = sys.argv
        _child(stage, int(rank), int(port), ckpt, marker)
    else:
        unittest.main()
