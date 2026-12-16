"""Target: dcp_overwrite_perrank, but each save goes through dcp.async_save(...).result().
Every rank still commits its own __{rank}.metadata with use_collectives=False. The only change is the
save path: async_save stages the state dict and writes it from a background thread, so the save is
completed before .result() returns. Waiting on .result() keeps the save synchronous with the training
loop, so a crash can only land inside the save itself, the same window the sync per-rank target has.

Phases and CLI are the same as dcp_overwrite.py; the runner drives it unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F

from .common import arm_from_env

SAVE_EVERY = 5
ARM_STEP = 10  # checkpoint-5 already exists; inject while checkpoint-10 is being saved
MAX_STEPS = 30
RANK = int(os.environ.get("RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))


def batch(step: int):
    g = torch.Generator().manual_seed(1000 * step + RANK)  # a pure function of the step: resume can replay it
    x = torch.randn(16, 8, generator=g)
    return x, x.sum(1, keepdim=True)


def build():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    # DDP averages gradients across ranks (as loop_ddp does); without it each rank drifts on its own data
    wrapped = torch.nn.parallel.DistributedDataParallel(model) if WORLD > 1 else model
    return model, wrapped, opt


def state_of(model, opt, step):
    return {"model": model.state_dict(), "optim": opt.state_dict(), "step": torch.tensor(step)}


LATEST = "checkpoint-latest"


def save_checkpoint(out, step, model, opt):
    # same directory every time: the new save overwrites the files of the previous one
    fut = dcp.async_save(state_of(model, opt, step), checkpoint_id=os.path.join(out, LATEST), use_collectives=False)
    fut.result()  # block until this rank's save has finished, so the loop never runs ahead of the write


def latest_checkpoint(out):
    path = os.path.join(out, LATEST)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"no {LATEST} directory to resume from")
    return path


def load_checkpoint(ckpt, model, opt) -> int:
    for p in model.parameters():  # SGD makes its momentum buffers on the first step; dcp.load then overwrites them
        p.grad = torch.zeros_like(p)
    opt.step()
    for p in model.parameters():
        p.grad = None
    state = state_of(model, opt, 0)
    dcp.load(state, checkpoint_id=ckpt)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optim"])
    return int(state["step"])


def train(out, model, wrapped, opt, start, stop_at=None, arm=False):
    for step in range(start + 1, MAX_STEPS + 1):
        x, y = batch(step)
        opt.zero_grad()
        F.mse_loss(wrapped(x), y).backward()
        opt.step()
        if step % SAVE_EVERY == 0:
            if arm and step == ARM_STEP:
                arm_from_env(RANK)
            save_checkpoint(out, step, model, opt)
        if stop_at and step == stop_at:
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["reference", "train", "resume"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if WORLD > 1:
        dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    model, wrapped, opt = build()

    if a.phase == "reference":
        train(a.out, model, wrapped, opt, 0)
        torch.save(model.state_dict(), os.path.join(a.out, f"final_rank{RANK}.pt"))
    elif a.phase == "train":
        train(a.out, model, wrapped, opt, 0, stop_at=ARM_STEP, arm=True)
    else:
        outcome = {"raised": None, "message": "", "resumed_from_step": None}
        try:
            start = load_checkpoint(latest_checkpoint(a.out), model, opt)
            outcome["resumed_from_step"] = start
            train(a.out, model, wrapped, opt, start)
            torch.save(model.state_dict(), os.path.join(a.out, f"final_rank{RANK}.pt"))
        except BaseException as e:  # noqa: BLE001 - every failure mode is a result; DCP's CheckpointException is a BaseException
            outcome.update(raised=type(e).__name__, message=str(e)[:200])
        with open(os.path.join(a.out, f"outcome_rank{RANK}.json"), "w") as f:
            json.dump(outcome, f)
        if outcome["raised"]:
            sys.exit(3)


if __name__ == "__main__":
    main()
