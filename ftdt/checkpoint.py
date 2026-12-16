"""Crash-consistent distributed checkpoints.

Layout of one checkpoint (a directory, published atomically):

    <root>/step_00000150/
        shared.pt         model, optimizer, LR scheduler, grad scaler, sampler, step  (rank 0)
        rank00000.pt      that rank's RNG states (Python, NumPy, torch CPU, CUDA)
        ...
        manifest.json     step, world size, SHA-256 of every file  (written last)

Protocol: every rank writes its file into step_N.tmp/ (each file via tmp + fsync +
rename), barrier, then rank 0 writes the manifest and renames step_N.tmp -> step_N.
A directory without the .tmp suffix and with a matching manifest is complete; a crash
at any point leaves either the previous checkpoint set or a .tmp directory that is
ignored and cleaned up. On load, checksums are verified and a corrupt or partial
checkpoint is skipped in favour of the next older one.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

STEP_RE = re.compile(r"^step_(\d{8})$")


# ---------------------------------------------------------------- RNG state
def capture_rng() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# ---------------------------------------------------------------- file helpers
def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def torch_bytes(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_hash(state_dict: dict) -> str:
    """SHA-256 over all tensors of a (nested) state dict, in sorted key order."""
    h = hashlib.sha256()

    def visit(prefix, obj):
        if isinstance(obj, torch.Tensor):
            h.update(prefix.encode())
            h.update(obj.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
        elif isinstance(obj, dict):
            for k in sorted(obj, key=str):
                visit(f"{prefix}/{k}", obj[k])
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                visit(f"{prefix}/{i}", v)
        else:
            h.update(f"{prefix}={obj!r}".encode())

    visit("", state_dict)
    return h.hexdigest()


def _barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


# ---------------------------------------------------------------- manager
class CheckpointManager:
    def __init__(self, root: str | Path, rank: int = 0, world: int = 1, keep: int = 3):
        self.root, self.rank, self.world, self.keep = Path(root), rank, world, keep
        if rank == 0:
            self.root.mkdir(parents=True, exist_ok=True)
        _barrier()

    def _dir(self, step: int) -> Path:
        return self.root / f"step_{step:08d}"

    def save(self, step: int, shared: dict, per_rank: dict) -> dict:
        """Collective: every rank must call it. Returns timing info (rank 0 meaningful)."""
        t0 = time.perf_counter()
        final, tmp = self._dir(step), self.root / f"step_{step:08d}.tmp"
        if self.rank == 0:
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir()
        _barrier()
        atomic_write_bytes(tmp / f"rank{self.rank:05d}.pt", torch_bytes(per_rank))
        if self.rank == 0:
            atomic_write_bytes(tmp / "shared.pt", torch_bytes(shared))
        _barrier()
        nbytes = 0
        if self.rank == 0:
            files = sorted(p.name for p in tmp.iterdir() if p.suffix == ".pt")
            manifest = {"step": step, "world": self.world, "time": time.time(),
                        "files": {f: sha256_file(tmp / f) for f in files}}
            nbytes = sum((tmp / f).stat().st_size for f in files)
            atomic_write_bytes(tmp / "manifest.json", json.dumps(manifest, indent=1).encode())
            _fsync_dir(tmp)
            if final.exists():                 # re-saving a step after a resume
                shutil.rmtree(final)
            os.rename(tmp, final)
            _fsync_dir(self.root)
            self._prune()
        _barrier()
        return {"step": step, "seconds": time.perf_counter() - t0, "bytes": nbytes}

    def _prune(self) -> None:
        for p in self.root.glob("step_*.tmp"):
            shutil.rmtree(p, ignore_errors=True)
        for p in self.complete_dirs()[self.keep:]:
            shutil.rmtree(p, ignore_errors=True)

    def complete_dirs(self) -> list[Path]:
        """Published checkpoint directories, newest first (not yet verified)."""
        if not self.root.exists():
            return []
        dirs = [p for p in self.root.iterdir() if p.is_dir() and STEP_RE.match(p.name)]
        return sorted(dirs, key=lambda p: p.name, reverse=True)

    @staticmethod
    def verify(path: Path) -> tuple[bool, str]:
        try:
            manifest = json.loads((path / "manifest.json").read_text())
        except (OSError, ValueError) as e:
            return False, f"manifest unreadable: {e}"
        for name, digest in manifest["files"].items():
            f = path / name
            if not f.exists():
                return False, f"missing {name}"
            if sha256_file(f) != digest:
                return False, f"checksum mismatch in {name}"
        return True, "ok"

    def find_latest_valid(self) -> tuple[Path | None, list[dict]]:
        """Newest checkpoint that passes verification, plus the ones rejected on the way."""
        rejected = []
        for path in self.complete_dirs():
            ok, why = self.verify(path)
            if ok:
                return path, rejected
            rejected.append({"path": path.name, "reason": why})
        return None, rejected

    def load(self, path: Path) -> tuple[dict, dict | None]:
        """Returns (shared state, this rank's RNG state or None if world size changed)."""
        manifest = json.loads((path / "manifest.json").read_text())
        shared = torch.load(path / "shared.pt", map_location="cpu", weights_only=False)
        per_rank = None
        if manifest["world"] == self.world:
            per_rank = torch.load(path / f"rank{self.rank:05d}.pt", map_location="cpu",
                                  weights_only=False)
        return shared, per_rank
