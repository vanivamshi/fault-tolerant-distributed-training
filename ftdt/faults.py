"""Fault injection, driven by the FT_FAULTS environment variable.

FT_FAULTS is a comma-separated list of  kind@step[:target]  entries:

  kill_rank@230:3      global rank 3 SIGKILLs itself before step 230 (process crash;
                       torchrun restarts the workers, which resume from the last checkpoint)
  node_fail@410:1      node 1 dies before step 410: its torchrun agent and all its workers
                       are SIGKILLed (the Slurm job fails and is requeued)
  preempt@120          rank 0 asks Slurm to deliver SIGUSR1 to the batch script, the same
                       signal Slurm sends ahead of a time limit or preemption
                       (#SBATCH --signal=B:USR1@...); the job checkpoints and requeues
  corrupt_kill@330     rank 0 truncates the newest checkpoint's shared.pt, then SIGKILLs
                       itself; recovery must detect the bad checksum and use an older one

Each fault fires once: a marker file is created atomically in <run_dir>/faults/ before
acting, so a fault does not fire again when the step is recomputed after the restart.
"""
from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path


def parse(spec: str) -> list[tuple[str, int, int]]:
    faults = []
    for item in filter(None, (s.strip() for s in spec.split(","))):
        kind, rest = item.split("@")
        step, _, target = rest.partition(":")
        faults.append((kind, int(step), int(target or 0)))
    return faults


def _claim(run_dir: Path, kind: str, step: int) -> bool:
    d = run_dir / "faults"
    d.mkdir(exist_ok=True)
    try:
        fd = os.open(d / f"{kind}@{step}", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.close(fd)
    return True


def _kill_node(agent_pid: int) -> None:
    """SIGKILL this node's torchrun agent, every worker it spawned, then ourselves."""
    victims = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                ppid = int((p / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            if ppid == agent_pid and int(p.name) != os.getpid():
                victims.append(int(p.name))
    for pid in [agent_pid, *victims]:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    os.kill(os.getpid(), signal.SIGKILL)


class FaultInjector:
    def __init__(self, spec: str, run_dir: Path, rank: int, node_rank: int, local_rank: int,
                 latest_checkpoint):
        self.faults = parse(spec or "")
        self.run_dir, self.rank = run_dir, rank
        self.node_rank, self.local_rank = node_rank, local_rank
        self.latest_checkpoint = latest_checkpoint    # callable -> Path | None
        self.log = None                               # callable(dict), set by trainer

    def before_step(self, step: int) -> None:
        for kind, at, target in self.faults:
            if at != step:
                continue
            if kind == "kill_rank" and self.rank == target:
                if _claim(self.run_dir, kind, at):
                    self._event(kind, step, target)
                    os.kill(os.getpid(), signal.SIGKILL)
            elif kind == "node_fail" and self.node_rank == target and self.local_rank == 0:
                if _claim(self.run_dir, kind, at):
                    self._event(kind, step, target)
                    _kill_node(os.getppid())
            elif kind == "preempt" and self.rank == 0:
                if _claim(self.run_dir, kind, at):
                    self._event(kind, step, target)
                    job = os.environ["SLURM_JOB_ID"]
                    subprocess.run(["scancel", "--batch", "--signal=USR1", job], check=True)
            elif kind == "corrupt_kill" and self.rank == 0:
                if _claim(self.run_dir, kind, at):
                    ckpt = self.latest_checkpoint()
                    if ckpt is not None:
                        f = ckpt / "shared.pt"
                        with open(f, "r+b") as fh:
                            fh.truncate(f.stat().st_size // 2)
                    self._event(kind, step, target, corrupted=ckpt.name if ckpt else None)
                    os.kill(os.getpid(), signal.SIGKILL)

    def _event(self, kind, step, target, **extra):
        # Written by the faulting process itself, synchronously, before it dies.
        if self.log:
            self.log({"event": "fault", "kind": kind, "step": step, "target": target,
                      "rank": self.rank, **extra})
