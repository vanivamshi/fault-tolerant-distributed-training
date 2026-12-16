#!/bin/bash
# Fault-tolerant multi-node training job.
#
#   RUN=/path/to/run sbatch -N 2 scripts/train.sbatch [ftdt.train args...]
#
# Recovery layers:
#   1. In-allocation relaunch: a crashed worker or node step -> this script stops the
#      other steps and relaunches all of them (new rendezvous), resuming from the newest
#      valid checkpoint, without giving up the allocation.
#   2. Slurm requeue: relaunch budget exhausted -> this script requeues the job
#      (same job id, SLURM_RESTART_COUNT+1), which resumes from the checkpoint.
#   3. Preemption / time limit: Slurm sends SIGUSR1 to this script (--signal=B:USR1@T);
#      the trap creates $RUN/PREEMPT, the ranks checkpoint at the next step boundary and
#      exit, and the job is requeued.
#
#SBATCH --job-name=ftdt
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@60
#SBATCH --output=%x-%j.out
set -u
RUN=${RUN:?set RUN to the run directory}
NPROC=${NPROC:-2}                    # workers (ranks) per node
MAX_REQUEUES=${MAX_REQUEUES:-5}
MAX_RELAUNCH=${MAX_RELAUNCH:-3}      # relaunches inside one allocation after a failure
MAX_RESTARTS=${MAX_RESTARTS:-0}      # torchrun per-node restarts (raced across nodes; off)
PY=${PY:-python3}
mkdir -p "$RUN"
log() { echo "[sbatch $(date +%T) job=$SLURM_JOB_ID requeue=${SLURM_RESTART_COUNT:-0}] $*"; }

trap 'log "SIGUSR1: preemption notice -> $RUN/PREEMPT"; touch "$RUN/PREEMPT"' USR1
rm -f "$RUN/PREEMPT"
if [[ -f "$RUN/DONE" ]]; then log "already done"; exit 0; fi

nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
head=${nodes[0]}
echo "{\"time\": $(date +%s.%N), \"event\": \"job_start\", \"job\": \"$SLURM_JOB_ID\", \"requeue\": ${SLURM_RESTART_COUNT:-0}}" >> "$RUN/events.jsonl"

# Launch one job step per node; on failure, relaunch inside the same allocation
# (fresh rendezvous id and port each time, so new workers never meet stale peers).
# (A single multi-node srun is the usual form; this local test cluster runs several
# slurmd daemons on one host, which only supports per-node steps.)
launch=0
while :; do
  port=$((20000 + (SLURM_JOB_ID * 100 + ${SLURM_RESTART_COUNT:-0} * 10 + launch) % 20000))
  log "launch $launch: nodes=${nodes[*]} rendezvous=$head:$port nproc_per_node=$NPROC"
  pids=()
  for i in "${!nodes[@]}"; do
    is_host=$([[ $i -eq 0 ]] && echo 1 || echo 0)
    srun --nodes=1 --ntasks=1 --nodelist="${nodes[$i]}" --overlap \
      env OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo FT_LAUNCH="$launch" \
      "$PY" -m torch.distributed.run \
        --nnodes="${#nodes[@]}" --nproc-per-node="$NPROC" \
        --max-restarts="$MAX_RESTARTS" \
        --rdzv-backend=c10d --rdzv-endpoint="$head:$port" \
        --rdzv-id="ftdt-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}-$launch" \
        --rdzv-conf="is_host=$is_host,join_timeout=120" \
        -m ftdt.train --run-dir "$RUN" "$@" &
    pids+=($!)
  done

  # Poll (rather than `wait`, which a trapped signal interrupts). If any node's step
  # fails, stop the others so the whole launch can be retried.
  failed=0
  while :; do
    for idx in "${!pids[@]}"; do
      pid=${pids[$idx]}
      kill -0 "$pid" 2>/dev/null && continue
      wait "$pid"; rc=$?
      unset 'pids[idx]'
      if [[ $rc -ne 0 ]]; then log "launch $launch: step on node $idx exited rc=$rc"; failed=1; fi
    done
    if [[ $failed -eq 1 && ${#pids[@]} -gt 0 ]]; then
      log "stopping remaining steps"; kill "${pids[@]}" 2>/dev/null; wait; pids=()
    fi
    [[ ${#pids[@]} -eq 0 ]] && break
    sleep 1
  done

  [[ -f "$RUN/DONE" || -f "$RUN/PREEMPT" || $failed -eq 0 ]] && break
  launch=$((launch + 1))
  if [[ $launch -gt $MAX_RELAUNCH ]]; then log "relaunch budget exhausted"; break; fi
  echo "{\"time\": $(date +%s.%N), \"event\": \"relaunch\", \"launch\": $launch}" >> "$RUN/events.jsonl"
done

if [[ -f "$RUN/DONE" ]]; then log "training complete"; exit 0; fi
if [[ ${SLURM_RESTART_COUNT:-0} -ge $MAX_REQUEUES ]]; then
  log "giving up after $MAX_REQUEUES requeues"; exit 1
fi
reason=$([[ -f "$RUN/PREEMPT" ]] && echo preempted || echo failed)
log "not finished ($reason): requeueing"
echo "{\"time\": $(date +%s.%N), \"event\": \"requeue\", \"reason\": \"$reason\", \"job\": \"$SLURM_JOB_ID\"}" >> "$RUN/events.jsonl"
scontrol requeue "$SLURM_JOB_ID"
exit 0
