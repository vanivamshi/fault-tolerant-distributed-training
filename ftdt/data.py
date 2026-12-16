"""Deterministic data pipeline whose position can be saved and restored exactly.

The corpus is synthetic (sequences from a fixed random bigram model), so runs need
no downloads and a known entropy floor exists. Two things make the pipeline's state
non-trivial, which is what the checkpoint must capture:

* ResumableSampler: a per-epoch global permutation and the position inside it.
  The position is counted in *global* samples, so a job can resume with a different
  number of ranks and still continue from the same sample.
* Per-sample augmentation (random crop + token noise) draws from Python's and NumPy's
  global RNGs, so those RNG states must be checkpointed too for an exact resume.
"""
from __future__ import annotations

import random

import numpy as np
import torch

VOCAB = 64
CTX = 64            # tokens the model sees
STORED_LEN = 80     # stored sequence length (room for a random crop)
NOISE_P = 0.05      # probability an input token is replaced by a random token


def make_corpus(n_seq: int = 20000, seed: int = 1234) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    trans = rng.dirichlet(np.full(VOCAB, 0.05), size=VOCAB)   # peaked bigram model
    cum = trans.cumsum(1)
    x = np.empty((n_seq, STORED_LEN), np.int64)
    x[:, 0] = rng.integers(0, VOCAB, n_seq)
    u = rng.random((n_seq, STORED_LEN))
    for t in range(1, STORED_LEN):
        x[:, t] = (cum[x[:, t - 1]] < u[:, t, None]).sum(1)
    return torch.from_numpy(np.minimum(x, VOCAB - 1))


class ResumableSampler:
    """Yields global batches of sample indices; state = (epoch, position in epoch)."""

    def __init__(self, n: int, global_batch: int, seed: int):
        self.n, self.global_batch, self.seed = n, global_batch, seed
        self.epoch, self.pos = 0, 0
        self._perm_epoch, self._perm = None, None

    def _perm_for(self, epoch: int) -> torch.Tensor:
        if self._perm_epoch != epoch:
            g = torch.Generator().manual_seed(self.seed * 100003 + epoch)
            self._perm, self._perm_epoch = torch.randperm(self.n, generator=g), epoch
        return self._perm

    def next_global_batch(self) -> torch.Tensor:
        if self.pos + self.global_batch > self.n:       # drop the ragged tail
            self.epoch, self.pos = self.epoch + 1, 0
        idx = self._perm_for(self.epoch)[self.pos:self.pos + self.global_batch]
        self.pos += self.global_batch
        return idx

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "pos": self.pos, "seed": self.seed,
                "n": self.n, "global_batch": self.global_batch}

    def load_state_dict(self, sd: dict) -> None:
        if (sd["seed"], sd["n"]) != (self.seed, self.n):
            raise ValueError(f"sampler state is for a different dataset/seed: {sd}")
        self.epoch, self.pos = sd["epoch"], sd["pos"]


def rank_slice(global_idx: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    micro = len(global_idx) // world
    return global_idx[rank * micro:(rank + 1) * micro]


def make_batch(corpus: torch.Tensor, idx: torch.Tensor):
    """Random crop (Python RNG) and token noise (NumPy RNG) per sample."""
    inputs, targets = [], []
    for i in idx.tolist():
        off = random.randrange(0, STORED_LEN - CTX)
        seq = corpus[i, off:off + CTX + 1]
        inp = seq[:-1].clone()
        mask = np.random.random(CTX) < NOISE_P
        if mask.any():
            inp[torch.from_numpy(mask)] = torch.from_numpy(
                np.random.randint(0, VOCAB, int(mask.sum())).astype(np.int64))
        inputs.append(inp)
        targets.append(seq[1:])
    return torch.stack(inputs), torch.stack(targets)
