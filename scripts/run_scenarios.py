#!/usr/bin/env python3
"""Run the fault scenarios on Slurm, one job at a time, and compare each against an
uninterrupted reference run, step by step and bit for bit.

    python3 scripts/run_scenarios.py                 # run everything not yet done
    python3 scripts/run_scenarios.py --only worker_crash,preemption
    python3 scripts/run_scenarios.py --report-only   # just rebuild results/summary.*

Resumable: a finished scenario (final.json present, or recorded as stopped) is skipped,
and a scenario whose Slurm job is still queued or running is waited on, not resubmitted.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
STEPS = 600
CRASH = "kill_rank@230:3"

# name: dict(faults, args, nodes, nproc, ref, sbatch, phases)
#   ref: which reference the scenario is compared with
SCENARIOS = {
    "reference":          dict(faults="", ref=None),
    "reference_repeat":   dict(faults="", ref="reference"),
    "worker_crash":       dict(faults=CRASH, ref="reference"),
    "node_failure":       dict(faults="node_fail@410:1", ref="reference"),
    "preemption":         dict(faults="preempt@120", ref="reference"),
    "corrupt_checkpoint": dict(faults="corrupt_kill@330", ref="reference"),
    "multi_fault":        dict(faults="kill_rank@90:1,preempt@200,node_fail@330:1,"
                                      "kill_rank@480:2,corrupt_kill@540", ref="reference"),
    # Real Slurm time limit: 3-minute jobs, SIGUSR1 60 s before the limit, the run is
    # stretched to ~4 minutes so it needs several chained allocations.
    "walltime_chain":     dict(faults="", args=["--step-sleep", "0.15"], ref="reference",
                               sbatch=["--time=3", "--signal=B:USR1@60"], env={"MAX_REQUEUES": "10"}),
    # Elastic: checkpoint at step 300 on 2 nodes x 2 ranks, continue on 1 node x 2 ranks.
    "shrink_to_1_node":   dict(faults="", ref="reference", phases=[
                               dict(faults="preempt@300", nodes=2, env={"MAX_REQUEUES": "0"}),
                               dict(faults="", nodes=1)]),
    # Ablations: the same crash, but one piece of state is not restored on resume.
    "ablate_rng":         dict(faults=CRASH, args=["--no-restore", "rng"], ref="reference"),
    "ablate_data":        dict(faults=CRASH, args=["--no-restore", "data"], ref="reference"),
    "ablate_optim":       dict(faults=CRASH, args=["--no-restore", "optim"], ref="reference"),
    "ablate_sched":       dict(faults=CRASH, args=["--no-restore", "sched"], ref="reference"),
    # PyTorch DDP instead of the flat all-reduce.
    "ddp_reference":      dict(faults="", args=["--ddp"], ref=None),
    "ddp_worker_crash":   dict(faults=CRASH, args=["--ddp"], ref="ddp_reference"),
    # One GPU, fp16 autocast + GradScaler, CUDA RNG.
    "gpu_reference":      dict(faults="", args=["--device", "cuda", "--amp"], nodes=1, nproc=1,
                               ref=None),
    "gpu_worker_crash":   dict(faults="kill_rank@230:0", args=["--device", "cuda", "--amp"],
                               nodes=1, nproc=1, ref="gpu_reference"),
}


def squeue_has(job: str) -> bool:
    out = subprocess.run(["squeue", "-h", "-j", job], capture_output=True, text=True).stdout
    return bool(out.strip())


def submit(run: Path, faults: str, args: list[str], nodes: int, nproc: int,
           sbatch: list[str], env_extra: dict) -> str:
    env = dict(os.environ, RUN=str(run), NPROC=str(nproc), FT_FAULTS=faults, **env_extra)
    cmd = ["sbatch", "--parsable", f"--chdir={ROOT}", f"--nodes={nodes}",
           f"--output={run}/slurm-%j.out", *sbatch, str(ROOT / "scripts/train.sbatch"),
           "--steps", str(STEPS), *args]
    return subprocess.run(cmd, env=env, check=True, capture_output=True,
                          text=True).stdout.strip().split(";")[0]


def wait(job: str, timeout: float) -> None:
    t0 = time.time()
    while squeue_has(job):
        if time.time() - t0 > timeout:
            raise TimeoutError(f"job {job} still running after {timeout:.0f}s")
        time.sleep(3)


def run_scenario(name: str, spec: dict, timeout: float) -> None:
    run = RUNS / name
    run.mkdir(parents=True, exist_ok=True)
    state_f = run / "driver_state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {"phase": 0, "job": None}
    phases = spec.get("phases") or [dict(faults=spec["faults"])]
    while state["phase"] < len(phases):
        ph = phases[state["phase"]]
        if state["job"] and squeue_has(state["job"]):
            print(f"[{name}] waiting for job {state['job']}", flush=True)
        elif not state["job"]:
            state["job"] = submit(run, ph.get("faults", ""), spec.get("args", []),
                                  ph.get("nodes", spec.get("nodes", 2)),
                                  ph.get("nproc", spec.get("nproc", 2)),
                                  spec.get("sbatch", []), {**spec.get("env", {}), **ph.get("env", {})})
            state_f.write_text(json.dumps(state))
            print(f"[{name}] phase {state['phase']} submitted job {state['job']}", flush=True)
        wait(state["job"], timeout)
        state = {"phase": state["phase"] + 1, "job": None}
        state_f.write_text(json.dumps(state))
    print(f"[{name}] finished: {'final.json' if (run / 'final.json').exists() else 'NO final.json'}",
          flush=True)


# ---------------------------------------------------------------- analysis
def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def analyze(name: str) -> dict | None:
    run = RUNS / name
    if not (run / "final.json").exists():
        return None
    spec = SCENARIOS[name]
    metrics, events = read_jsonl(run / "metrics.jsonl"), read_jsonl(run / "events.jsonl")
    final = json.loads((run / "final.json").read_text())
    per_step = {}
    for m in metrics:                       # recomputed steps: keep the latest value
        per_step[m["step"]] = m["loss"]
    out = {"name": name, "faults": spec.get("faults") or
           ",".join(p["faults"] for p in spec.get("phases", []) if p.get("faults")) or "-",
           "final_loss": final["loss"], "model_sha256": final["model_sha256"],
           "steps_logged": len(per_step), "step_executions": len(metrics),
           "recomputed_steps": len(metrics) - len(per_step)}
    out["jobs_started"] = sum(e["event"] == "job_start" for e in events)
    out["requeues"] = sum(e["event"] == "requeue" for e in events)
    starts = [e for e in events if e["event"] == "start"]
    out["process_starts"] = len(starts)
    out["rejected_checkpoints"] = [r for e in starts for r in e["rejected_checkpoints"]]
    ck = [e for e in events if e["event"] == "checkpoint"]
    out["checkpoint_seconds_mean"] = sum(e["seconds"] for e in ck) / len(ck)
    out["checkpoint_bytes"] = ck[-1]["bytes"]
    t_first, t_last = metrics[0]["time"], metrics[-1]["time"]
    out["train_wall_seconds"] = t_last - t_first

    # Recovery: for each interruption (fault or preemption), the time until training made
    # progress again, and how many steps had to be recomputed.
    recov = []
    for e in events:
        if e["event"] not in ("fault", "preempted"):
            continue
        if e["event"] == "fault" and e["kind"] == "preempt":
            continue                       # the 'preempted' event marks the actual stop
        after = [m for m in metrics if m["time"] > e["time"] and m["attempt"] != e["attempt"]]
        resumed = [s for s in starts if s["time"] > e["time"]]
        if after and resumed:
            recov.append({"kind": e.get("kind", "preemption"), "at_step": e["step"],
                          "resumed_from": resumed[0]["resumed_from"],
                          "seconds_to_progress": after[0]["time"] - e["time"]})
    out["recoveries"] = recov

    ref = spec.get("ref")
    if ref:
        r = analyze_ref(ref)
        if r:
            ref_steps, ref_final = r
            common = sorted(set(per_step) & set(ref_steps))
            diffs = [abs(per_step[s] - ref_steps[s]) for s in common]
            first = next((s for s in common if per_step[s] != ref_steps[s]), None)
            out["vs_reference"] = {
                "reference": ref,
                "steps_compared": len(common),
                "steps_bitwise_equal": sum(d == 0 for d in diffs),
                "first_differing_step": first,
                "max_abs_loss_diff": max(diffs) if diffs else None,
                "final_loss_diff": final["loss"] - ref_final["loss"],
                "final_weights_identical": final["model_sha256"] == ref_final["model_sha256"],
                "final_optimizer_identical": final["optim_sha256"] == ref_final["optim_sha256"],
            }
    return out


def analyze_ref(name: str):
    run = RUNS / name
    if not (run / "final.json").exists():
        return None
    steps = {m["step"]: m["loss"] for m in read_jsonl(run / "metrics.jsonl")}
    return steps, json.loads((run / "final.json").read_text())


def report() -> None:
    rows = [r for r in (analyze(n) for n in SCENARIOS) if r]
    (ROOT / "results" / "summary.json").write_text(json.dumps(rows, indent=1))
    lines = ["| scenario | faults injected | jobs / process starts | recomputed steps | "
             "steps bitwise equal to reference | final weights identical | final loss diff |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        v = r.get("vs_reference")
        eq = f"{v['steps_bitwise_equal']}/{v['steps_compared']}" if v else "(reference)"
        ident = ("yes" if v["final_weights_identical"] else "**no**") if v else "-"
        fdiff = f"{v['final_loss_diff']:+.2e}" if v else "-"
        lines.append(f"| {r['name']} | `{r['faults']}` | {r['jobs_started']} / {r['process_starts']} "
                     f"| {r['recomputed_steps']} | {eq} | {ident} | {fdiff} |")
    lines += ["", "| scenario | interruption | at step | resumed from | seconds until training resumed |",
              "|---|---|---|---|---|"]
    for r in rows:
        for x in r["recoveries"]:
            lines.append(f"| {r['name']} | {x['kind']} | {x['at_step']} | {x['resumed_from']} | "
                         f"{x['seconds_to_progress']:.1f} |")
    lines += ["", "| scenario | checkpoint size | mean checkpoint time | training wall time |",
              "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['checkpoint_bytes']/1e6:.2f} MB | "
                     f"{r['checkpoint_seconds_mean']*1000:.0f} ms | {r['train_wall_seconds']:.0f} s |")
    rej = [(r["name"], x) for r in rows for x in r["rejected_checkpoints"]]
    if rej:
        lines += ["", "Checkpoints rejected during recovery:", ""]
        lines += [f"- {n}: `{x['path']}` ({x['reason']})" for n, x in rej]
    (ROOT / "results" / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--timeout", type=float, default=1200)
    a = ap.parse_args()
    if not a.report_only:
        names = [n for n in a.only.split(",") if n] or list(SCENARIOS)
        for n in names:
            run_scenario(n, SCENARIOS[n], a.timeout)
    report()


if __name__ == "__main__":
    main()
