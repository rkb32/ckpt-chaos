"""Crash every save boundary, resume, and tabulate what came back.

Running and judging are separate: each crash point saves a result.json with the
raw ResumeOutcome, so changing the rules in invariants.py needs only --judge,
not a re-run. Multi-rank jobs are launched here (not with torchrun, whose
rendezvous fails on Windows torch builds without libuv).
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .invariants import ResumeOutcome, classify  # torch is imported lazily: `run` mode needs only the stdlib

ROOT = Path(__file__).resolve().parent.parent
TARGETS = {
    "hf_trainer": "ckpt_chaos.targets.hf_trainer",
    "loop_ddp": "ckpt_chaos.targets.loop_ddp",
    "dcp_ddp": "ckpt_chaos.targets.dcp_ddp",
    "dcp_overwrite": "ckpt_chaos.targets.dcp_overwrite",
    "dcp_overwrite_perrank": "ckpt_chaos.targets.dcp_overwrite_perrank",
    "dcp_overwrite_async": "ckpt_chaos.targets.dcp_overwrite_async",
    "fsdp_dcp": "ckpt_chaos.targets.fsdp_dcp",
    "accelerate_loop": "ckpt_chaos.targets.accelerate_loop",
    "accelerate_guarded": "ckpt_chaos.targets.accelerate_guarded",
    "accelerate_auto": "ckpt_chaos.targets.accelerate_auto",
    "lightning_trainer": "ckpt_chaos.targets.lightning_trainer",
}
PEER_GRACE_S = 3  # after one rank dies, how long the others may run on before we tear them down
SINGLE_RANK_TARGETS = {"accelerate_guarded", "accelerate_loop"}  # rank-0-only outputs; reject multi-rank (accelerate_auto allowed: 2-rank HARD_FAILs carry the cause label)


def validate_bench_ranks(target: str, ranks: int) -> None:
    if ranks > 1 and target in SINGLE_RANK_TARGETS:
        raise ValueError(f"{target} only supports a single rank; use --ranks 1")


def _env(extra=None) -> dict:
    env = dict(
        os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8", TRANSFORMERS_VERBOSITY="error",
        HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
    )
    extra_path = os.environ.get("CKPT_CHAOS_PREPEND_PYTHONPATH")  # load a patched copy of a library, e.g. for a PR
    if extra_path:
        env["PYTHONPATH"] = os.pathsep.join([str(Path(extra_path).resolve()), env["PYTHONPATH"]])
    env.update(extra or {})
    return env


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _launch(target: str, phase: str, out: Path, extra=None, ranks: int = 1, timeout: int = 240) -> int:
    """Run the target as `ranks` processes. Returns the first non-zero exit code, else 0."""
    return _launch_ex(target, phase, out, extra, ranks, timeout)[0]


def _launch_ex(target: str, phase: str, out: Path, extra=None, ranks: int = 1, timeout: int = 240) -> tuple[int, bool]:
    """As _launch, plus whether the job was killed for running past `timeout` (a hang, not a crash)."""
    validate_bench_ranks(target, ranks)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", TARGETS[target], phase, "--out", str(out)]
    port, procs = _free_port(), []
    for r in range(ranks):
        env = _env(extra)
        if ranks > 1:
            env.update(RANK=str(r), LOCAL_RANK=str(r), WORLD_SIZE=str(ranks), MASTER_ADDR="127.0.0.1",
                       MASTER_PORT=str(port), USE_LIBUV="0")
            if target == "lightning_trainer":  # tells Lightning the ranks are already launched: don't re-spawn
                env["TORCHELASTIC_RUN_ID"] = "ckpt-chaos"
        log = open(out.parent / f"{phase}_rank{r}.log", "w")
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
    start, first_fail, timed_out = time.time(), None, False
    while any(p.poll() is None for p in procs):
        if first_fail is None and any(p.poll() not in (None, 0) for p in procs):
            first_fail = time.time()
        if time.time() - start > timeout:
            timed_out = True
        if (first_fail and time.time() - first_fail > PEER_GRACE_S) or timed_out:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            break
        time.sleep(0.2)
    codes = [p.wait() for p in procs]
    return next((c for c in codes if c), 0), timed_out


def _profile(ckpt: Path) -> dict[str, int]:
    return {p.name: p.stat().st_size for p in ckpt.iterdir()}


def _is_complete(ckpt: Path, healthy: dict[str, int]) -> bool:
    """Complete = every healthy file is present, binaries at full size, JSON parseable."""
    for name, size in healthy.items():
        p = ckpt / name
        if not p.exists():
            return False
        if name.endswith(".json"):
            try:
                json.loads(p.read_text())
            except ValueError:
                return False
        elif name.endswith(".pkl"):  # RNG state: size varies between runs. Check the zip container, never unpickle
            import zipfile

            try:
                if not zipfile.is_zipfile(p):
                    return False
                with zipfile.ZipFile(p) as z:
                    if z.testzip() is not None:
                        return False
            except zipfile.BadZipFile:
                return False
        elif name.endswith(".metadata"):  # DCP writes .metadata.tmp then renames: presence = fully written. Pickled, so its size varies between runs
            if p.stat().st_size == 0:
                return False
        elif p.stat().st_size != size:
            return False
    return True


def _newest_complete(out: Path, healthy: dict[str, int]) -> int:
    steps = [int(m.group(1)) for p in out.iterdir() if p.is_dir() and (m := re.fullmatch(r"checkpoint-(\d+)", p.name))
             and _is_complete(p, healthy)]
    return max(steps, default=0)


def _lightning_newest(out: Path, healthy: dict[str, int]) -> int:
    """Lightning checkpoints are single .ckpt files: complete means it loads, newest means highest global_step."""
    import torch

    best = 0
    for p in (out / "checkpoints").glob("*.ckpt"):
        try:
            best = max(best, torch.load(p, map_location="cpu", weights_only=False)["global_step"])
        except Exception:  # noqa: BLE001 - a file that does not load is simply not a complete checkpoint
            pass
    return best


def _auto_newest(out: Path, healthy: dict[str, int]) -> int:
    """accelerate_auto: checkpoints/checkpoint_K is the save at step (K + 1) * SAVE_EVERY. Newest complete K."""
    from .targets.accelerate_loop import SAVE_EVERY

    d = out / "checkpoints"
    ks = [int(m.group(1)) for p in (d.iterdir() if d.is_dir() else [])
          if (m := re.fullmatch(r"checkpoint_(\d+)", p.name)) and _is_complete(p, healthy)]
    return (max(ks) + 1) * SAVE_EVERY if ks else 0


def _latest_incomplete(out: Path, healthy: dict[str, int]) -> bool:
    """accelerate_auto: the folder Accelerate resumes from (highest checkpoint_K, no completeness check) is incomplete."""
    d = out / "checkpoints"
    ks = [int(m.group(1)) for p in (d.iterdir() if d.is_dir() else [])
          if (m := re.fullmatch(r"checkpoint_(\d+)", p.name))]
    return bool(ks) and not _is_complete(d / f"checkpoint_{max(ks)}", healthy)


def _tree(out: Path) -> str:
    """Recursive listing of out/ with sizes; empty directories included."""
    lines = []
    for p in sorted(out.rglob("*")):
        rel = p.relative_to(out).as_posix()
        lines.append(f"{rel}/" if p.is_dir() else f"{rel}  {p.stat().st_size}")
    return "\n".join(lines) + "\n"


def _metadata_is_last_written(d: Path) -> bool:
    """DCP writes .metadata after every shard. A .metadata older than a shard is left over from an earlier save."""
    meta = d / ".metadata"
    shards = [p for p in d.iterdir() if p.name != ".metadata"]
    return meta.exists() and all(meta.stat().st_mtime_ns >= p.stat().st_mtime_ns for p in shards)


def _dcp_latest_newest(out: Path, healthy: dict[str, int]) -> int:
    """dcp_overwrite: one folder, overwritten in place. Its step comes from the data, since file sizes match across saves."""
    import torch
    import torch.distributed.checkpoint as dcp

    d = out / "checkpoint-latest"
    if not d.is_dir() or not _is_complete(d, healthy) or not _metadata_is_last_written(d):
        return 0
    st = {"step": torch.tensor(0)}
    try:
        dcp.load(st, checkpoint_id=str(d), no_dist=True)
    except BaseException:  # noqa: BLE001 - a folder that does not load is not a complete checkpoint
        return 0
    return int(st["step"])


def _rank_step(d: Path, rank: int) -> int | None:
    """Step stored by one rank's own files (__{rank}.metadata + __{rank}_*.distcp), read as a single-rank
    checkpoint in a temp folder. None if that rank's metadata is stale or does not load."""
    import shutil
    import tempfile

    import torch
    import torch.distributed.checkpoint as dcp

    meta = d / f"__{rank}.metadata"
    shards = list(d.glob(f"__{rank}_*.distcp"))
    if not meta.exists() or not shards or any(meta.stat().st_mtime_ns < p.stat().st_mtime_ns for p in shards):
        return None  # left over from an earlier save: a newer shard exists beside it (same check as _dcp_latest_newest)
    tmp = Path(tempfile.mkdtemp(prefix="perrank_newest_"))
    try:
        shutil.copy2(meta, tmp / ".metadata")
        for p in shards:
            shutil.copy2(p, tmp / p.name)
        st = {"step": torch.tensor(0)}
        dcp.load(st, checkpoint_id=str(tmp), no_dist=True)
        return int(st["step"])
    except BaseException:  # noqa: BLE001 - a rank whose files do not load is not a complete checkpoint
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _dcp_perrank_newest(out: Path, healthy: dict[str, int]) -> int:
    """dcp_overwrite_perrank: one folder, one __{rank}.metadata per rank. Every rank must be complete and not stale;
    the step is the OLDEST rank's, because ranks that committed different saves have no single consistent step."""
    d = out / "checkpoint-latest"
    if not d.is_dir() or not _is_complete(d, healthy):
        return 0
    ranks = sorted(int(m.group(1)) for p in d.iterdir() if (m := re.fullmatch(r"__(\d+)\.metadata", p.name)))
    if not ranks:
        return 0
    steps = [_rank_step(d, r) for r in ranks]
    return 0 if any(s is None for s in steps) else min(steps)


NEWEST = {"lightning_trainer": _lightning_newest, "accelerate_auto": _auto_newest,  # targets whose layout is not checkpoint-N/
          "dcp_overwrite": _dcp_latest_newest, "dcp_overwrite_perrank": _dcp_perrank_newest,
          "dcp_overwrite_async": _dcp_perrank_newest}


def _weights_diff(ref: Path, got: Path) -> float:
    import torch

    a = torch.load(ref, map_location="cpu", weights_only=True)
    b = torch.load(got, map_location="cpu", weights_only=True)
    if a.keys() != b.keys():
        return float("inf")
    return max((a[k] - b[k]).abs().max().item() for k in a)


def _events(log: Path) -> list[tuple[int, str, str, bool]]:
    rows = []
    if log.exists() and log.stat().st_size:
        for line in log.read_text().strip().splitlines():
            n, kind, name, tornable = line.split("\t")
            rows.append((int(n), kind, name, tornable == "1"))
    return rows


def _collect(out: Path, ranks: int, ref_final: Path) -> tuple[str | None, int | None, float | None, bool]:
    """Merge the per-rank resume outcomes into (raised, resumed_from_step, weights_diff, ranks_agree)."""
    ocs = []
    for r in range(ranks):
        p = out / f"outcome_rank{r}.json"
        ocs.append(json.loads(p.read_text()) if p.exists() else {"raised": "ChildDied", "resumed_from_step": None})
    raised = [o["raised"] for o in ocs if o["raised"]]
    if raised:
        real = [x for x in raised if x != "ChildDied"]
        return (real or raised)[0], None, None, True
    steps = {o["resumed_from_step"] for o in ocs}
    finals = [out / f"final_rank{r}.pt" for r in range(ranks)]
    diff = _weights_diff(ref_final, finals[0])
    agree = len(steps) == 1 and all(_weights_diff(finals[0], f) == 0 for f in finals[1:])
    return None, ocs[0]["resumed_from_step"], diff, agree


def _run_point(cfg, order, point) -> dict:
    work, target, ranks, base = cfg["work"], cfg["target"], cfg["ranks"], cfg["base"]
    plan, healthy, ref_final = cfg["plan"], cfg["healthy"], cfg["ref_final"]
    is_control = point is None or point[0] == "ctl"  # ("ctl", i) = the i-th fault-free control
    ctl = point[1] if point is not None and is_control else 0
    rank, n, mode = (0, None, "before") if is_control else point
    wd = work / (f"pt_control_{ctl}" if is_control else f"pt_r{rank}_{n}_{mode}")
    out = wd / "out"
    wd.mkdir(parents=True)
    extra = dict(base, CKPT_CHAOS_WATCH=str(out), CKPT_CHAOS_LOG=str(wd / "events.log"))
    if not is_control:
        extra.update(CKPT_CHAOS_CRASH_AT=str(n), CKPT_CHAOS_MODE=mode, CKPT_CHAOS_CRASH_RANK=str(rank))
    rc, _ = _launch_ex(target, "train", out, extra, ranks)

    seen = _events(wd / f"events.log.rank{rank}")
    drift = (not is_control) and (not seen or seen[-1][:3] != plan[(rank, n)][:3])
    newest = NEWEST.get(target, _newest_complete)(out, healthy)  # measured before resume repairs anything
    incomplete = target == "accelerate_auto" and _latest_incomplete(out, healthy)

    (wd / "tree.txt").write_text(_tree(out))  # before resume, empty folders included; CI artifacts drop empty folders
    _, resume_timed_out = _launch_ex(target, "resume", out, base, ranks)
    # a rank that never wrote an outcome died before the resume try block (setup: gloo, import, timeout)
    outcome_missing = any(not (out / f"outcome_rank{r}.json").exists() for r in range(ranks))
    raised, resumed, diff, agree = _collect(out, ranks, ref_final)
    tag = "" if ranks == 1 else f"r{rank} "
    if is_control:
        label = "no crash (control)" if ctl == 0 else f"no crash (control {ctl + 1})"
    else:
        label = f"{tag}#{n} {plan[(rank, n)][1]}:{plan[(rank, n)][2]} [{mode}]"
    op = out / "outcome_rank0.json"
    skipped = json.loads(op.read_text()).get("skipped", []) if op.exists() else []  # guarded target only
    # per-rank resume step, so a SILENT_DIVERGENCE can say whether the ranks resumed from different steps
    resumed_steps = [json.loads((out / f"outcome_rank{r}.json").read_text()).get("resumed_from_step")
                     if (out / f"outcome_rank{r}.json").exists() else None for r in range(ranks)]
    rec = {
        "order": order, "label": label, "rc": rc, "crashed": rc != 0, "drift": drift, "skipped": skipped,
        "resumed_steps": resumed_steps,
        "outcome": asdict(ResumeOutcome(raised, resumed, newest, diff, agree)), "incomplete_latest": incomplete,
        "resume_timed_out": resume_timed_out, "outcome_missing": outcome_missing, "seen_events": len(seen),
    }
    (wd / "result.json").write_text(json.dumps(rec))
    return rec


@dataclass
class Row:
    label: str
    crashed: bool
    drift: bool
    outcome: ResumeOutcome
    verdict: str
    skipped: list = field(default_factory=list)
    cause: str = ""


def _real_raise(raised: str | None) -> bool:
    """A raised name that is a real resume failure, not the placeholder for a rank that wrote no outcome."""
    return bool(raised) and raised != "ChildDied"


def _judge(rec: dict) -> Row:
    o = ResumeOutcome(**rec["outcome"])
    if rec.get("swallowed"):
        verdict = "SWALLOWED"  # a full disk was injected, the job exited 0, and a kept checkpoint is missing
    elif (rec.get("resume_timed_out") or rec.get("outcome_missing", o.raised == "ChildDied")) and not _real_raise(o.raised):
        # no rank reported a real exception and a resume never wrote its outcome: a hang or a setup error.
        # A real exception from any rank still counts (a peer killed in the grace period is not an env failure).
        verdict = "ENV_FAIL"
    elif rec["label"].startswith("no crash") and rec.get("rc", 0) != 0:
        verdict = "CONTROL_FAIL"  # the fault-free run itself died: the save protocol is broken before any crash
    else:
        try:
            verdict = classify(o)
        except NotImplementedError:
            verdict = "(todo)"
    cause = "newest checkpoint incomplete" if verdict == "HARD_FAIL" and rec.get("incomplete_latest") else ""
    if verdict == "SILENT_DIVERGENCE" and not o.ranks_agree:
        steps = rec.get("resumed_steps") or []
        cause = ("ranks resumed from different steps" if len(set(steps)) > 1
                 else "ranks ended with different weights")
    return Row(rec["label"], rec["crashed"], rec["drift"], o, verdict, rec.get("skipped", []), cause)


def rejudge(work: Path) -> list[Row]:
    recs = sorted((json.loads(p.read_text()) for p in work.glob("pt_*/result.json")), key=lambda r: r["order"])
    return [_judge(r) for r in recs]


def run_matrix(work: Path, jobs: int = 3, ranks: int = 1, target: str = "hf_trainer", strategy: str = "direct",
               controls: int = 1, fs: str = "unknown") -> list[Row]:
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    import platform
    from .byo import _versions  # lazy: `run` mode must stay stdlib-only
    (work / "bench_meta.json").write_text(json.dumps({
        "target": target, "ranks": ranks, "strategy": strategy, "controls": controls, "fs": fs,
        "platform": platform.system(), "versions": _versions()}, indent=1), encoding="utf-8")
    base = {"CKPT_CHAOS_STRATEGY": strategy}
    ref = work / "reference" / "out"
    _launch(target, "reference", ref, base, ranks)
    dry = work / "dry" / "out"
    _launch(target, "train", dry, dict(base, CKPT_CHAOS_WATCH=str(dry), CKPT_CHAOS_LOG=str(work / "dry" / "events.log")), ranks)
    if target == "accelerate_auto":  # healthy profile = newest save, so _auto_newest can test each folder
        latest = max(int(m.group(1)) for p in (dry / "checkpoints").iterdir()
                     if (m := re.fullmatch(r"checkpoint_(\d+)", p.name)))
        healthy = _profile(dry / "checkpoints" / f"checkpoint_{latest}")
    elif target in ("dcp_overwrite", "dcp_overwrite_perrank", "dcp_overwrite_async"):  # one folder, overwritten in place: its files are the healthy profile
        healthy = _profile(dry / "checkpoint-latest")
    elif target in NEWEST:
        healthy = {}
    else:
        healthy_dir = dry / "checkpoint-10"
        healthy = _profile(healthy_dir if healthy_dir.exists() else dry / "checkpoint-10.tmp")
    plan = {}
    for r in range(ranks):
        for n, kind, name, tornable in _events(work / "dry" / f"events.log.rank{r}"):
            plan[(r, n)] = (n, kind, name, tornable)
    points = [("ctl", i) for i in range(controls)] + [(r, n, "before") for (r, n) in plan] \
        + [(r, n, "torn") for (r, n), v in plan.items() if v[3]]
    print(f"{target}/{strategy}, {ranks} rank(s): {len(plan)} save events -> {len(points)} runs "
          f"(incl. {controls} control{'s' if controls != 1 else ''}), {jobs} at a time", flush=True)

    cfg = dict(work=work, target=target, ranks=ranks, base=base, plan=plan, healthy=healthy,
               ref_final=ref / "final_rank0.pt", controls=controls)
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(lambda ip: _run_point(cfg, ip[0], ip[1]), enumerate(points)))
    print(f"done in {time.time() - t0:.0f}s\n")
    return rejudge(work)


def flake_check(work: Path, jobs: int, ranks: int, target: str, strategy: str, n: int) -> tuple[int, int]:
    """Run the fault-free job n times and count failures. A race in the save protocol shows up here
    with no crash injected, and a single control run can pass by luck."""
    base = {"CKPT_CHAOS_STRATEGY": strategy}

    def failed(i: int) -> bool:
        return _launch(target, "reference", work / f"flake_{i}" / "out", base, ranks) != 0

    with ThreadPoolExecutor(jobs) as ex:
        results = list(ex.map(failed, range(n)))
    return sum(results), n


def print_table(rows: list[Row]) -> None:
    known = any(r.outcome.newest_complete_step for r in rows)  # `run` mode cannot tell which checkpoints are complete
    print(f"{'crash point':<58}{'newest ok':>10}  {'resume result':<26}{'weights diff':>13}  verdict")
    for r in rows:
        o = r.outcome
        result = f"RAISED {o.raised}" if o.raised else f"resumed from step {o.resumed_from_step}"
        if not o.raised and not o.ranks_agree:
            result += " (ranks differ)"
        diff = "-" if o.weights_diff is None else f"{o.weights_diff:.2e}"
        newest = str(o.newest_complete_step) if known else "-"
        flag = "" if r.crashed or r.label.startswith("no crash") else "  [DID NOT CRASH]"
        flag += "  [PLAN DRIFT]" if r.drift else ""
        flag += f"  [skipped: {'; '.join(r.skipped)}]" if r.skipped else ""
        flag += f"  [{r.cause}]" if r.cause else ""
        print(f"{r.label:<58}{newest:>10}  {result:<26}{diff:>13}  {r.verdict}{flag}")
    counts = Counter(r.verdict for r in rows)
    print("\n" + "  ".join(f"{v}: {c}" for v, c in sorted(counts.items())))
