"""Fault-tolerant distributed training entry point (launch with torchrun, or plain python
for a single process).

Every step is deterministic given the checkpointed state, so an interrupted-and-resumed
run can be compared bit for bit against an uninterrupted one. What is checkpointed:

  model weights, optimizer (AdamW moments + step counts), LR scheduler, AMP grad scaler,
  sampler position (epoch + global sample offset), global step, and per-rank RNG states
  (Python, NumPy, torch CPU, torch CUDA).

Fault handling:
  * worker crash           -> torchrun --max-restarts restarts all workers, which resume
                              from the newest valid checkpoint
  * node loss / job failure -> the batch script requeues the Slurm job (same job id)
  * preemption / time limit -> Slurm sends SIGUSR1 to the batch script, which creates
                              <run_dir>/PREEMPT; ranks agree on it with an all-reduce,
                              checkpoint at the step boundary, exit, and the job requeues
  * corrupt checkpoint      -> checksums fail, the next older checkpoint is used
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .checkpoint import CheckpointManager, capture_rng, restore_rng, state_hash
from .data import CTX, VOCAB, ResumableSampler, make_batch, make_corpus, rank_slice
from .faults import FaultInjector
from .model import TinyGPT

RESTORABLE = ("rng", "data", "optim", "sched")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--global-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-seq", type=int, default=20000)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast + GradScaler (cuda)")
    ap.add_argument("--ddp", action="store_true",
                    help="use torch DDP for gradient sync instead of one flat all-reduce")
    ap.add_argument("--no-restore", default="",
                    help=f"ablation: comma list of state NOT restored on resume: {RESTORABLE}")
    ap.add_argument("--step-sleep", type=float, default=0.0,
                    help="seconds to sleep per step (stretch runs for wall-clock tests)")
    return ap.parse_args(argv)


class Ctx:
    """Process-group facts, with no-op collectives when running as a single process."""

    def __init__(self, device: str):
        self.distributed = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
        self.rank = int(os.environ.get("RANK", 0))
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.node_rank = int(os.environ.get("GROUP_RANK", 0))
        if device == "cuda":
            torch.cuda.set_device(self.local_rank % torch.cuda.device_count())
            self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = torch.device("cpu")
        if self.distributed:
            dist.init_process_group("nccl" if device == "cuda" else "gloo",
                                    timeout=dt.timedelta(seconds=120))

    def all_reduce_(self, t, op=None):
        if self.distributed:
            dist.all_reduce(t, op=op or dist.ReduceOp.SUM)
        return t

    def broadcast_object(self, obj):
        if not self.distributed:
            return obj
        box = [obj]
        dist.broadcast_object_list(box, src=0)
        return box[0]


def lr_lambda(warmup: int, total: int):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return f


def seed_rank_rngs(seed: int, rank: int, salt: int = 0) -> None:
    s = seed * 1_000_003 + rank * 7919 + salt
    random.seed(s)
    np.random.seed(s % 2**32)
    torch.manual_seed(s)            # also seeds CUDA


def flat_all_reduce_grads(ctx: Ctx, params) -> None:
    """Average gradients with one all-reduce over a single flat buffer in a fixed order."""
    grads = [p.grad for p in params]
    flat = torch.cat([g.reshape(-1) for g in grads])
    ctx.all_reduce_(flat)
    flat /= ctx.world
    off = 0
    for g in grads:
        n = g.numel()
        g.copy_(flat[off:off + n].view_as(g))
        off += n


def main(argv=None) -> int:
    t_proc = time.time()
    args = parse_args(argv)
    skip = {s for s in args.no_restore.split(",") if s}
    assert skip <= set(RESTORABLE), skip
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    ctx = Ctx(args.device)
    run_dir = Path(args.run_dir)
    if ctx.rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
    if ctx.distributed:
        dist.barrier()
    attempt = (f"job{os.environ.get('SLURM_JOB_ID', '-')}"
               f".requeue{os.environ.get('SLURM_RESTART_COUNT', '0')}"
               f".launch{os.environ.get('FT_LAUNCH', '0')}"
               f".restart{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}")

    def log_event(rec: dict) -> None:
        rec = {"time": time.time(), "attempt": attempt, **rec}
        with open(run_dir / "events.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ---- model and training state (identical init on every rank)
    torch.manual_seed(args.seed)
    model = TinyGPT(VOCAB, CTX, d=args.d_model, layers=args.layers).to(ctx.device)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(args.warmup, args.steps))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    corpus = make_corpus(args.n_seq)
    sampler = ResumableSampler(len(corpus), args.global_batch, args.seed)
    assert args.global_batch % ctx.world == 0, "global batch must divide by world size"
    seed_rank_rngs(args.seed, ctx.rank)
    ddp_model = (torch.nn.parallel.DistributedDataParallel(model) if args.ddp and ctx.distributed
                 else model)

    # ---- resume
    ckpt = CheckpointManager(run_dir / "checkpoints", ctx.rank, ctx.world, args.keep)
    choice = None
    if ctx.rank == 0:
        path, rejected = ckpt.find_latest_valid()
        choice = {"path": str(path) if path else None, "rejected": rejected}
    choice = ctx.broadcast_object(choice)
    step, resumed_from, rng_restored = 0, None, False
    if choice["path"]:
        shared, per_rank = ckpt.load(Path(choice["path"]))
        step = resumed_from = shared["step"]
        model.load_state_dict(shared["model"])
        if "optim" not in skip:
            opt.load_state_dict(shared["optim"])
        if "sched" not in skip:
            sched.load_state_dict(shared["sched"])
        else:
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(args.warmup, args.steps))
        scaler.load_state_dict(shared["scaler"])
        if "data" not in skip:
            sampler.load_state_dict(shared["sampler"])
        if "rng" not in skip and per_rank is not None:
            restore_rng(per_rank["rng"])
            rng_restored = True
        elif per_rank is None:      # world size changed: data stays exact, RNG reseeded
            seed_rank_rngs(args.seed, ctx.rank, salt=step)
    if ctx.rank == 0:
        log_event({"event": "start", "world": ctx.world, "resumed_from": resumed_from,
                   "rejected_checkpoints": choice["rejected"], "rng_restored": rng_restored,
                   "skip_restore": sorted(skip), "setup_seconds": time.time() - t_proc})

    def current_checkpoint():
        dirs = ckpt.complete_dirs()
        return dirs[0] if dirs else None

    faults = FaultInjector(os.environ.get("FT_FAULTS", ""), run_dir, ctx.rank, ctx.node_rank,
                           ctx.local_rank, current_checkpoint)
    faults.log = log_event

    def save(step_: int) -> None:
        shared = {"step": step_, "model": model.state_dict(), "optim": opt.state_dict(),
                  "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                  "sampler": sampler.state_dict(), "args": vars(args)}
        info = ckpt.save(step_, shared, {"rng": capture_rng()})
        if ctx.rank == 0:
            log_event({"event": "checkpoint", **info})

    # ---- train
    model.train()
    metrics = open(run_dir / "metrics.jsonl", "a") if ctx.rank == 0 else None
    last_saved, mean_loss = resumed_from, float("nan")
    while step < args.steps:
        faults.before_step(step)
        idx = rank_slice(sampler.next_global_batch(), ctx.rank, ctx.world)
        x, y = (t.to(ctx.device) for t in make_batch(corpus, idx))
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
            loss = ddp_model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if ctx.distributed and not args.ddp:
            flat_all_reduce_grads(ctx, params)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        mean_loss = ctx.all_reduce_(loss.detach().float().reshape(1).clone()).item() / ctx.world
        if metrics:
            metrics.write(json.dumps({"step": step, "loss": mean_loss, "lr": sched.get_last_lr()[0],
                                      "attempt": attempt, "time": time.time()}) + "\n")
            metrics.flush()
        if args.step_sleep:
            time.sleep(args.step_sleep)

        if step % args.ckpt_every == 0 or step == args.steps:
            save(step)
            last_saved = step
        # Preemption notice: rank 0 sees the flag file; all ranks agree via all-reduce.
        flag = torch.tensor([float(ctx.rank == 0 and (run_dir / "PREEMPT").exists())],
                            device=ctx.device)
        if ctx.all_reduce_(flag, dist.ReduceOp.MAX if ctx.distributed else None).item() > 0:
            if last_saved != step:
                save(step)
            if ctx.rank == 0:
                log_event({"event": "preempted", "step": step})
            break

    if step >= args.steps and ctx.rank == 0:
        final = {"step": step, "loss": mean_loss,
                 "model_sha256": state_hash(model.state_dict()),
                 "optim_sha256": state_hash(opt.state_dict()["state"])}
        (run_dir / "final.json").write_text(json.dumps(final, indent=1))
        (run_dir / "DONE").touch()
        log_event({"event": "done", **final})
    if metrics:
        metrics.close()
    if ctx.distributed:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
