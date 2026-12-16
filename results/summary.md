| scenario | faults injected | jobs / process starts | recomputed steps | steps bitwise equal to reference | final weights identical | final loss diff |
|---|---|---|---|---|---|---|
| reference | `-` | 1 / 1 | 0 | (reference) | - | - |
| reference_repeat | `-` | 1 / 1 | 0 | 600/600 | yes | +0.00e+00 |
| worker_crash | `kill_rank@230:3` | 1 / 2 | 30 | 600/600 | yes | +0.00e+00 |
| node_failure | `node_fail@410:1` | 1 / 2 | 10 | 600/600 | yes | +0.00e+00 |
| preemption | `preempt@120` | 2 / 2 | 0 | 600/600 | yes | +0.00e+00 |
| corrupt_checkpoint | `corrupt_kill@330` | 1 / 2 | 80 | 600/600 | yes | +0.00e+00 |
| multi_fault | `kill_rank@90:1,preempt@200,node_fail@330:1,kill_rank@480:2,corrupt_kill@540` | 2 / 6 | 190 | 600/600 | yes | +0.00e+00 |
| walltime_chain | `-` | 3 / 3 | 0 | 600/600 | yes | +0.00e+00 |
| shrink_to_1_node | `preempt@300` | 2 / 2 | 0 | 303/600 | **no** | +5.15e-02 |
| ablate_rng | `kill_rank@230:3` | 1 / 2 | 30 | 200/600 | **no** | +5.17e-02 |
| ablate_data | `kill_rank@230:3` | 1 / 2 | 30 | 200/600 | **no** | -1.50e-02 |
| ablate_optim | `kill_rank@230:3` | 1 / 2 | 30 | 201/600 | **no** | -1.66e-03 |
| ablate_sched | `kill_rank@230:3` | 1 / 2 | 30 | 201/600 | **no** | +4.63e-04 |
| ddp_reference | `-` | 1 / 1 | 0 | (reference) | - | - |
| ddp_worker_crash | `kill_rank@230:3` | 1 / 2 | 30 | 475/600 | **no** | +0.00e+00 |
| gpu_reference | `-` | 1 / 1 | 0 | (reference) | - | - |
| gpu_worker_crash | `kill_rank@230:0` | 1 / 2 | 30 | 600/600 | yes | +0.00e+00 |

| scenario | interruption | at step | resumed from | seconds until training resumed |
|---|---|---|---|---|
| worker_crash | kill_rank | 230 | 200 | 12.6 |
| node_failure | node_fail | 410 | 400 | 12.6 |
| preemption | preemption | 126 | 126 | 183.6 |
| corrupt_checkpoint | corrupt_kill | 330 | 250 | 13.9 |
| multi_fault | kill_rank | 90 | 50 | 13.9 |
| multi_fault | preemption | 206 | 206 | 178.2 |
| multi_fault | node_fail | 330 | 300 | 11.4 |
| multi_fault | kill_rank | 480 | 450 | 12.4 |
| multi_fault | corrupt_kill | 540 | 450 | 11.5 |
| walltime_chain | preemption | 290 | 290 | 161.7 |
| walltime_chain | preemption | 544 | 544 | 162.1 |
| shrink_to_1_node | preemption | 303 | 303 | 13.0 |
| ablate_rng | kill_rank | 230 | 200 | 12.9 |
| ablate_data | kill_rank | 230 | 200 | 12.6 |
| ablate_optim | kill_rank | 230 | 200 | 12.0 |
| ablate_sched | kill_rank | 230 | 200 | 11.5 |
| ddp_worker_crash | kill_rank | 230 | 200 | 14.3 |
| gpu_worker_crash | kill_rank | 230 | 200 | 8.3 |

| scenario | checkpoint size | mean checkpoint time | training wall time |
|---|---|---|---|
| reference | 5.15 MB | 33 ms | 75 s |
| reference_repeat | 5.15 MB | 41 ms | 72 s |
| worker_crash | 5.15 MB | 38 ms | 88 s |
| node_failure | 5.15 MB | 36 ms | 85 s |
| preemption | 5.15 MB | 47 ms | 256 s |
| corrupt_checkpoint | 5.15 MB | 33 ms | 97 s |
| multi_fault | 5.15 MB | 40 ms | 330 s |
| walltime_chain | 5.15 MB | 52 ms | 508 s |
| shrink_to_1_node | 5.12 MB | 38 ms | 99 s |
| ablate_rng | 5.15 MB | 46 ms | 102 s |
| ablate_data | 5.15 MB | 42 ms | 90 s |
| ablate_optim | 5.15 MB | 48 ms | 88 s |
| ablate_sched | 5.15 MB | 33 ms | 90 s |
| ddp_reference | 5.15 MB | 53 ms | 74 s |
| ddp_worker_crash | 5.15 MB | 44 ms | 90 s |
| gpu_reference | 5.11 MB | 64 ms | 30 s |
| gpu_worker_crash | 5.11 MB | 59 ms | 39 s |

Checkpoints rejected during recovery:

- corrupt_checkpoint: `step_00000300` (checksum mismatch in shared.pt)
- multi_fault: `step_00000500` (checksum mismatch in shared.pt)
