"""Bounded registered NYC/S0/seed42 main lane; no automatic retries or test evaluation.

Run: python -m ecr.lane --out OUT --backup NFS_METADATA_DIR
Each fit is a separate process: CPU fits and backup waits hold no CUDA context.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import uuid

import pandas as pd

from . import cli

# Training order is operational only; registered alias/tie order remains unchanged.
ORDER = ("B0", "D0", "B4a", "B5", "G1", "G2", "B3", "B4b", "B6", "B1", "B2")
GPU_BOOT = """
import sys, torch
from ecr.models.deberta import vram_gate
from ecr.cli import main
vram_gate()
torch.cuda.set_per_process_memory_fraction(32*1024**3/torch.cuda.get_device_properties(0).total_memory, 0)
main(sys.argv[1:])
"""


def attempt_guard(P, approvals=(), run_id=None):
    """A crashed/gate-refused child is an attempt, not an unrun slot (L174/543)."""
    lp = P.out / "registered_nyc_S0_seed42_main"
    ledger = lp / "child_attempts.csv"
    if ledger.exists():
        rows = pd.read_csv(ledger, keep_default_na=False).drop_duplicates("attempt_id", keep="last")
        for r in rows.to_dict("records"):
            if (r["dataset_id"], r["split_id"]) != (P.ds, P.sp) or (run_id is not None and r["run_id"] != run_id):
                continue
            if r["status"] != "completed" and r["attempt_id"] not in approvals:
                raise RuntimeError(f"{r['run_id']}: {r['status']}; explicit approval required: {r['attempt_id']}")
    p = lp / "queue_status.json"
    if p.exists():
        state = json.loads(p.read_text())
        if state.get("status") != "LANE_FINISHED" and not state.get("attempt_id"):
            raise RuntimeError("legacy queue stop requires separate scoped approval/provenance; do not auto-retry")


def pending_commands(P: cli.Paths, approvals=()) -> list[list[str]]:
    if (P.ds, P.sp) != ("yelpnyc", "S0"):
        raise ValueError("This lane is bounded to yelpnyc/S0/seed42 main fits")
    attempt_guard(P, approvals)
    matrix = pd.read_csv(P.plan / "run_matrix.csv")
    rows = matrix[(matrix.dataset_id == P.ds) & (matrix.split_id == P.sp) & (matrix.seed == 42)
                  & (matrix.stage == "main")]
    if len(rows) != 11 or set(rows.model_id) != set(ORDER) or rows.run_key.nunique() != 11:
        raise RuntimeError("Frozen main run matrix does not match this lane")
    frozen = P.split / "tuning/frozen_settings.json"
    settings = json.loads(frozen.read_text()) if frozen.exists() else {}
    commands = []
    for m in ORDER:
        r = rows[rows.model_id == m].iloc[0]
        rid = cli.run_id(m, r.evaluation_regime, r.retention_id, rep=r.representation, pathway=r.pathway, seed=42)
        prev = cli.latest_run(P, rid)
        if prev is not None and prev["status"] == "completed":
            cli._load_scores(P, rid)
            continue
        if prev is not None and prev.get("attempt_id") not in approvals:
            raise RuntimeError(f"{rid}: {prev['status']}; retry requires explicit approval")
        if cli.score_path(P, rid).exists():
            raise RuntimeError(f"{rid}: unknown/incomplete existing artifact; use a new output scope")
        a = ["train", "--dataset", P.ds, "--split", P.sp, "--seed", "42", "--model", m,
             "--device", "cuda" if m in cli.C.GPU_MODELS else "cpu"]
        if m not in ("B0", "B2") and m not in settings:
            tuning_id = cli.run_id(m, "tuning", "CFULL", seed=42)
            tune = cli.latest_run(P, tuning_id)
            if tune is not None and tune.get("attempt_id") not in approvals:
                raise RuntimeError(f"{tuning_id}: incomplete freeze; retry requires explicit approval")
            commands.append([*a, "--tune", *(["--retry-attempt", tune["attempt_id"]] if tune else [])])
        elif m not in ("B0", "B2"):
            cli._setting_for(argparse.Namespace(tune=False), P, m)
        if prev:
            a += ["--retry-attempt", prev["attempt_id"]]
        commands.append(a)
    return commands


def verify_backup(snapshot: Path, manifest=None) -> dict:
    """Score/metadata restore gate only; this is NOT an epoch-resume backup."""
    man = manifest if manifest is not None else json.loads((snapshot / "completion.json").read_text())
    for name, digest in man["files"].items():
        p = snapshot / name
        if Path(name).is_absolute() or ".." in Path(name).parts or not p.is_file() or cli.C.file_sha256(p) != digest:
            raise RuntimeError(f"backup hash mismatch: {name}")
    rp = snapshot / "run_registry.csv"
    if rp.exists():
        rows = pd.read_csv(rp, keep_default_na=False).drop_duplicates(["dataset_id", "split_id", "run_id"], keep="last")
        for r in rows.to_dict("records"):
            if (r["dataset_id"], r["split_id"]) != (man["dataset_id"], man["split_id"]):
                raise RuntimeError("backup registry identity mismatch")
            if r["status"] not in ("completed", "tuning_completed"):
                continue
            folder = "tuning/scores" if r["status"] == "tuning_completed" else "runs"
            score = snapshot / folder / f"{r['run_id']}.parquet"
            producer = score.with_suffix(".manifest.json")
            if (str(score.relative_to(snapshot)) not in man["files"]
                    or str(producer.relative_to(snapshot)) not in man["files"]
                    or cli.C.file_sha256(score) != r.get("score_sha256")
                    or cli.C.file_sha256(producer) != r.get("producer_sha256")):
                raise RuntimeError("backup completed record has no matching score/producer hashes")
    return man


def backup_snapshot(P, backup, attempt_id):
    """L543/556: immutable generations; verified payload first, registry then completion last."""
    dst = Path(backup) / attempt_id
    dst.mkdir(parents=True, exist_ok=False)
    files = [p for pattern in ("runs/*.parquet", "runs/*.manifest.json", "tuning/*.json", "tuning/*.csv",
                               "tuning/scores/*.parquet", "tuning/scores/*.manifest.json", "seed*/T_manifest.json")
             for p in P.split.glob(pattern)]
    ledger = P.out / "registered_nyc_S0_seed42_main/child_attempts.csv"
    sources = [(p, str(p.relative_to(P.split))) for p in sorted(files)]
    if ledger.exists():
        sources.append((ledger, "child_attempts.csv"))
    if (P.split / "run_registry.csv").exists():
        sources.append((P.split / "run_registry.csv", "run_registry.csv"))
    hashes = {}
    for p, name in sources:
        digest = cli.C.file_sha256(p)
        with cli.reporting._atomic_target(dst / name) as tmp:
            shutil.copy2(p, tmp)
            if cli.C.file_sha256(tmp) != digest or cli.C.file_sha256(p) != digest:
                raise RuntimeError(f"backup source/copy changed: {p}")
        hashes[name] = digest
    manifest = {"dataset_id": P.ds, "split_id": P.sp, "attempt_id": attempt_id, "files": hashes,
                "scope": "scores and metadata only; raw data, T and model weights excluded; no epoch resume"}
    verify_backup(dst, manifest)
    cli.reporting.write_json(manifest, dst / "completion.json")
    verify_backup(dst)
    return dst


def process_identity(pid):
    p = Path(f"/proc/{pid}")
    try:
        return {"pid": pid, "uid": p.stat().st_uid,
                "start_ticks": (p / "stat").read_text().rsplit(")", 1)[1].split()[19]}
    except (OSError, IndexError):
        return {"pid": pid, "uid": None, "start_ticks": None}


def gpu_release_status(children):
    unknown = {"gpu_release_verified": None, "gpu_release_reason": "GPU query unavailable"}
    if not shutil.which("nvidia-smi"):
        return unknown
    try:
        query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=15)
        if query.returncode:
            return {**unknown, "gpu_release_reason": f"GPU query failed: {query.returncode}: {query.stderr}"}
        pids = {int(x.strip()) for x in query.stdout.splitlines() if x.strip()}
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        return {**unknown, "gpu_release_reason": f"GPU query failed: {e}"}
    if not children or any(c["uid"] != os.getuid() or c["start_ticks"] is None for c in children):
        return {**unknown, "gpu_release_reason": "owned PID/start/UID identity unavailable"}
    remaining = [c for c in children if c["pid"] in pids]
    if remaining:
        same = all(process_identity(c["pid"]) == c for c in remaining)
        return {"gpu_release_verified": False if same else None,
                "gpu_release_reason": "owned GPU PID remains" if same else "GPU PID identity ambiguous"}
    return {"gpu_release_verified": True, "gpu_release_reason": "successful GPU query: owned PIDs absent"}


def run_lane(P: cli.Paths, backup: Path, approvals=(), checkpoint_backup=None) -> None:
    lane = P.out / "registered_nyc_S0_seed42_main"
    lane.mkdir(parents=True, exist_ok=True)
    with (lane / "lane.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:48])
        commands = pending_commands(P, approvals) if approvals else pending_commands(P)
        child, attempt, owned = None, None, []
        status = {"status": "failed", "scope": "NYC/S0/seed42: 11 main fits only, not 741 runs"}

        def save_state():
            cli.reporting.write_json(status, lane / "queue_status.json")

        def stop(sig, _):
            raise KeyboardInterrupt(f"signal {sig}")

        previous_handler = signal.signal(signal.SIGTERM, stop)
        try:
            for a in commands:
                if checkpoint_backup is not None:
                    a = [*a, "--checkpoint-backup", str(checkpoint_backup)]
                m = a[a.index("--model") + 1]
                base = [sys.executable, "-u", "-c", GPU_BOOT] if m in cli.C.GPU_MODELS else [sys.executable, "-u", "-m", "ecr"]
                rid = cli.run_id(m, "tuning" if "--tune" in a else "main", seed=42)
                attempt = {"attempt_id": uuid.uuid4().hex, "dataset_id": P.ds, "split_id": P.sp, "run_id": rid,
                           "phase": "tuning" if "--tune" in a else "final", "status": "started",
                           "approved_attempts": json.dumps(list(approvals)), "failure_reason": ""}
                cli.reporting.append_csv(pd.DataFrame([attempt]), lane / "child_attempts.csv")
                status.update(status="running", model=m, run_id=rid, attempt_id=attempt["attempt_id"],
                              child_pid=None, lane_pid=os.getpid())
                save_state()  # Durable before spawn, including a failure inside GPU_BOOT.
                print(f"[lane] start {m}; tuning={'--tune' in a}", flush=True)
                child = subprocess.Popen([*base, "--out", str(P.out), *a],
                                         env={**os.environ, "ECR_ATTEMPT_ID": attempt["attempt_id"],
                                              "ECR_APPROVED_ATTEMPTS": json.dumps(list(approvals))})
                owned.append(process_identity(child.pid))
                attempt.update(owned[-1])
                status.update(child_pid=child.pid)
                save_state()
                rc = child.wait()
                attempt["exit_code"] = rc
                if rc:
                    raise RuntimeError(f"{m} exited {rc}; no automatic retry")
                if cli._load_scores(P, rid) is None:
                    raise RuntimeError(f"{rid}: child exit0 without verified scores")
                status["backup_snapshot"] = str(backup_snapshot(P, backup, attempt["attempt_id"]))
                attempt.update(status="completed")
                cli.reporting.append_csv(pd.DataFrame([attempt]), lane / "child_attempts.csv")
                print(f"[lane] {m} completed; score/metadata backup synchronized", flush=True)
                attempt = None
            status.update(status="LANE_FINISHED", child_pid=None)
        except BaseException as e:
            status.update(status="failed", failure_reason=f"{type(e).__name__}: {e}")
            raise
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            status.update(child_reaped=child is None or child.poll() is not None, **gpu_release_status(owned))
            if attempt is not None:
                attempt.update(status="failed", failure_reason=status.get("failure_reason", "unfinished"))
                cli.reporting.append_csv(pd.DataFrame([attempt]), lane / "child_attempts.csv")
                try:
                    status["backup_snapshot"] = str(backup_snapshot(P, backup / "failures", attempt["attempt_id"]))
                except Exception as e:
                    status["backup_failure"] = str(e)  # Never erase the local failure history.
            save_state()
            cli.reporting.write_json(status, lane / "cleanup.log")
            signal.signal(signal.SIGTERM, previous_handler)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--backup", required=True, type=Path, help="score/metadata snapshots only; not epoch recovery")
    ap.add_argument("--checkpoint-backup", type=Path, help="separate synchronous native/epoch backup root")
    ap.add_argument("--approve-attempt", action="append", default=[])
    a = ap.parse_args()
    run_lane(cli.Paths(a.out, "yelpnyc", "S0"), a.backup, a.approve_attempt, a.checkpoint_backup)


if __name__ == "__main__":
    main()
