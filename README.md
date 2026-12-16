# fault-tolerant-distributed-training

Distributed PyTorch training that survives crashes, node loss, preemption, Slurm time
limits and corrupt checkpoints, and resumes **bit for bit**. A run that is interrupted
and resumed ends with exactly the same weights, optimizer state and per-step losses as
a run that was never interrupted. Every claim below is checked by comparing SHA-256
hashes of the final state and every logged loss against an uninterrupted reference.

## What a checkpoint holds

| state | why it is needed |
|---|---|
| model weights | |
| optimizer (AdamW moments, step counts) | |
| LR scheduler | warmup + cosine schedule position |
| AMP grad scaler | fp16 loss scale on GPU |
| data state: sampler epoch + global sample offset | the next batch is the one the interrupted run would have used; counted in global samples, so it survives a change in the number of ranks |
| per-rank RNG: Python, NumPy, torch CPU, torch CUDA | dropout masks, random crops and token noise continue exactly |
| global step | |

Checkpoints are crash-consistent. Each rank writes its file into `step_N.tmp/` (write,
fsync, rename). After a barrier, rank 0 writes a manifest with the SHA-256 of every file
and renames the directory to `step_N`. On resume, rank 0 picks the newest checkpoint
whose checksums verify and broadcasts it to all ranks. Partial or corrupt checkpoints
are skipped in favour of the next older one. The last 3 are kept.

## Recovery paths

| failure | what happens |
|---|---|
| a worker process dies | the batch script stops the other job steps and relaunches all of them inside the same Slurm allocation with a fresh rendezvous; training resumes from the newest valid checkpoint |
| a node's processes die | same as above |
| preemption or time limit | Slurm sends `SIGUSR1` to the batch script ahead of time (`--signal=B:USR1@60`). The trap writes a flag file; ranks agree on it with an all-reduce, checkpoint at the next step boundary, and exit. The script then runs `scontrol requeue` (same job id) |
| relaunch budget used up | the job is requeued |
| corrupt or partial checkpoint | the checksum fails and the next older checkpoint is used |

## Results

Setup:
- A small GPT (2 layers, d=128, dropout 0.1) on a synthetic bigram-language corpus.
- 600 steps with a global batch of 64 and a checkpoint every 50 steps.
- **2 Slurm nodes × 2 ranks** (gloo, CPU).
- One GPU run uses an A40 with fp16 autocast.

Faults are injected at fixed steps by `FT_FAULTS` (see `ftdt/faults.py`). Each scenario
is compared with the uninterrupted reference. Full tables:
[results/summary.md](results/summary.md).

| scenario | what was injected | Slurm jobs / process launches | bitwise-equal steps | final weights identical |
|---|---|---|---|---|
| reference_repeat | nothing (determinism check) | 1 / 1 | 600/600 | yes |
| worker_crash | SIGKILL rank 3 at step 230 | 1 / 2 | 600/600 | yes |
| node_failure | SIGKILL node 2's agent and workers at step 410 | 1 / 2 | 600/600 | yes |
| preemption | real Slurm `SIGUSR1` at step 120, then requeue | 2 / 2 | 600/600 | yes |
| corrupt_checkpoint | truncate newest checkpoint, then crash | 1 / 2 | 600/600 | yes |
| multi_fault | 2 crashes, 1 node loss, 1 preemption, 1 corruption | 2 / 6 | 600/600 | yes |
| walltime_chain | real 3-minute Slurm time limit, chained jobs | 3 / 3 | 600/600 | yes |
| gpu_worker_crash | A40, fp16 + GradScaler, crash at step 230 | 1 / 2 | 600/600 | yes |

**All 8 recovery scenarios end with final weights and optimizer state identical to the
uninterrupted run, and with every logged loss identical.** In the corruption scenarios
the damaged checkpoint was detected (`checksum mismatch in shared.pt`), and training
resumed from the one before it.

Recovery time, measured from the fault to the next completed training step:

| path | time |
|---|---|
| crash or node loss → relaunch in the same allocation | 8–14 s (including recomputing the 10–90 steps since the last good checkpoint) |
| preemption or time limit → `scontrol requeue` | 160–185 s, almost all of it Slurm's wait before a requeued job starts again (about 145–170 s on this cluster); no steps lost, because the checkpoint is taken at the signal |

Checkpoint cost: 5.15 MB and about 40 ms each. At one checkpoint every 50 steps that is
about 0.5% of training time.

### Each piece of state is necessary (ablations)

The same crash at step 230 (resume from step 200), but one piece of state is
deliberately not restored:

| not restored | first differing step | max loss difference | final loss difference |
|---|---|---|---|
| RNG states | 201 | 0.067 | +0.052 |
| data position | 201 | 0.085 | −0.015 |
| optimizer state | 202 | 0.027 | −0.0017 |
| LR scheduler | 202 | 0.014 | +0.0005 |
| (nothing: full restore) | none | 0 | 0 |

Each omission breaks exactness on the first step after the resume. The RNG omission is
what you get from the common pattern of calling `manual_seed(seed)` again on restart.

### Limits found

- **torchrun's built-in restarts did not work across nodes here.** With
  `--max-restarts=3`, each node's agent restarted its own workers separately. New
  workers tried to connect to peers that had already been replaced (`Connection
  refused`, then a 120 s gloo timeout), until the restarts ran out. Recovery fell back
  to a Slurm requeue and took 293 s (`results/superseded/worker_crash_torchrun_restarts`).
  Relaunching all job steps from the batch script, with a new rendezvous id each time,
  fixed this: 12.6 s, still bitwise identical.
- **PyTorch DDP is not bitwise resumable.** With DDP, the crash run matched the DDP
  reference for 475 of 600 steps. Differences start at step 204 and are about 1e-7 in
  the loss. A likely cause is that DDP regroups gradient buckets after the first
  iteration of every new process, which changes the floating-point summation order. This
  has not been isolated further. The default here averages gradients with one all-reduce
  over a flat buffer in fixed parameter order, which resumes exactly.
- **Changing the number of ranks is not bitwise.** In `shrink_to_1_node`, training
  checkpointed at step 303 on 2 nodes × 2 ranks and continued on 1 node × 2 ranks.
  Model, optimizer and data position carry over exactly and the global batch stays 64.
  Per-rank RNG streams cannot be mapped to a new world size, so they are reseeded. The
  final loss is +0.05 from the reference, the same size as the RNG ablation.

## Test environment, and what was not tested

- Everything ran on **one machine** with one A40. "Multi-node" means 2 Slurm nodes
  (two `slurmd` daemons on loopback aliases; `scripts/setup_local_slurm.sh`) with a
  real Slurm controller: real `sbatch`, `srun`, signals, time limits and `requeue`.
  Inter-node traffic went over loopback, not a network.
- This Slurm build cannot run one `srun` step across two daemons on one host, so the
  batch script starts one step per node. On a real cluster that is also valid. A
  single `srun --ntasks-per-node=1` is the more common form.
- Node failure was simulated by killing all of a node's training processes. A real
  hardware failure would also take the node out of the allocation, and Slurm would
  requeue the job onto healthy nodes. That path, `--requeue` with a node marked down,
  was not exercised.
- The 4-rank runs use gloo on CPU. Multi-GPU NCCL was not possible with one GPU, so
  the GPU path (CUDA RNG, fp16 GradScaler) was tested with one rank.
- The model is small (0.4M parameters, 5 MB checkpoints). Checkpoint time at large
  scale would need sharded or asynchronous saving; that is not implemented here.

## Layout

```
ftdt/train.py            training loop, resume logic, preemption handling
ftdt/checkpoint.py       atomic checkpoints, manifest + SHA-256, fallback, RNG capture
ftdt/data.py             synthetic corpus, resumable sampler, augmentation
ftdt/model.py            small GPT (explicit attention, deterministic on CPU and GPU)
ftdt/faults.py           fault injection (kill rank, kill node, preempt, corrupt)
scripts/train.sbatch     multi-node Slurm job: relaunch, signal trap, requeue
scripts/run_scenarios.py runs all scenarios one job at a time, compares, writes results/
scripts/setup_local_slurm.sh   2-node Slurm cluster on one machine
tests/test_ftdt.py       12 unit tests, including an end-to-end crash/resume test
results/                 summary.md/json; per-run metrics, events and Slurm logs
                         (checkpoint files are not committed)
```

## Running

```bash
pip install torch numpy                       # tested with torch 2.8.0, Python 3.12
python3 -m unittest discover tests            # ~40 s

# On a Slurm cluster (or after scripts/setup_local_slurm.sh):
RUN=$PWD/runs/demo FT_FAULTS="kill_rank@230:3" sbatch --nodes=2 scripts/train.sbatch --steps 600
python3 scripts/run_scenarios.py              # all scenarios, about 45 minutes
```

`NPROC` sets ranks per node. `MAX_RELAUNCH` (default 3) and `MAX_REQUEUES` (default 5)
set the retry budgets. Pass `--device cuda --amp` for GPU training.
