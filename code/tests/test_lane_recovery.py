"""Real, bounded subprocess/copy/crash checks; no GPU calls or research fits."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from conftest import make_registry
from ecr import cli, lane


def setup_lane(tmp_path):
    P = cli.Paths(tmp_path / "out", "yelpnyc", "S0")
    P.audit.mkdir(parents=True)
    make_registry(n=80, dataset_id=P.ds, unlabeled=4).to_parquet(P.audit / "review_registry.parquet", index=False)
    cli.main(["--out", str(P.out), "plan"])
    cli.main(["--out", str(P.out), "prepare", "--dataset", P.ds])
    return P


def command(model="B0", tune=False):
    return ["train", "--dataset", "yelpnyc", "--split", "S0", "--seed", "42", "--model", model,
            "--device", "cpu", *(["--tune"] if tune else [])]


def test_real_gate_failure_is_durable_and_never_implicitly_retried(tmp_path, monkeypatch):
    P = setup_lane(tmp_path)
    monkeypatch.setattr(lane, "pending_commands", lambda _: [command("G2", True)])
    monkeypatch.setattr(lane, "GPU_BOOT", "import sys; print('synthetic gate refusal'); sys.exit(23)")
    monkeypatch.setattr(lane.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="23"):
        lane.run_lane(P, tmp_path / "backup")
    lp = P.out / "registered_nyc_S0_seed42_main"
    rows = pd.read_csv(lp / "child_attempts.csv")
    assert rows.iloc[0].status == "started" and rows.iloc[-1].status == "failed"
    assert rows.iloc[0].attempt_id == rows.iloc[-1].attempt_id
    assert rows.iloc[-1].run_id == cli.run_id("G2", "tuning") and rows.iloc[-1].phase == "tuning"
    state = json.loads((lp / "queue_status.json").read_text())
    assert state["child_reaped"] is True and state["gpu_release_verified"] is None
    assert "unavailable" in state["gpu_release_reason"]
    snap = lane.verify_backup(Path(state["backup_snapshot"]))
    assert snap["attempt_id"] == rows.iloc[-1].attempt_id
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="approval"):
        lane.pending_commands(P)


def test_started_child_survives_parent_crash_as_blocked_attempt(tmp_path):
    P = setup_lane(tmp_path)
    code = """
import os
from ecr import cli, lane
P = cli.Paths(os.environ['FIXTURE_OUT'], 'yelpnyc', 'S0')
lane.pending_commands = lambda _: [['train','--dataset','yelpnyc','--seed','42','--model','B0','--device','cpu']]
lane.subprocess.Popen = lambda *a, **k: os._exit(29)
lane.run_lane(P, P.out / 'backup')
"""
    p = subprocess.run([sys.executable, "-c", code], env={**os.environ, "FIXTURE_OUT": str(P.out)},
                       capture_output=True, text=True)
    assert p.returncode == 29, p.stderr
    rows = pd.read_csv(P.out / "registered_nyc_S0_seed42_main/child_attempts.csv")
    assert rows.iloc[-1].status == "started" and rows.iloc[-1].phase == "final"
    with pytest.raises(RuntimeError, match="approval"):
        lane.pending_commands(P)


def test_backup_copy_failure_never_publishes_completion(tmp_path, monkeypatch):
    P = setup_lane(tmp_path)
    cli.main(["--out", str(P.out), *command()])
    backup = tmp_path / "backup"
    first = lane.backup_snapshot(P, backup, "first")
    original = lane.shutil.copy2
    def fail_registry(src, dst, *a, **kw):
        if Path(src).name == "run_registry.csv":
            Path(dst).write_bytes(b"interrupted registry copy")
            raise OSError("synthetic copy crash")
        return original(src, dst, *a, **kw)
    monkeypatch.setattr(lane.shutil, "copy2", fail_registry)
    with pytest.raises(OSError, match="copy crash"):
        lane.backup_snapshot(P, backup, "second")
    assert lane.verify_backup(first)["attempt_id"] == "first"
    assert not (backup / "second" / "completion.json").exists()
    score = next((first / "runs").glob("*.parquet"))
    score.write_bytes(b"mutated backup score")
    with pytest.raises(RuntimeError, match="hash"):
        lane.verify_backup(first)


def test_legacy_failed_queue_blocks_even_without_registry(tmp_path):
    P = setup_lane(tmp_path)
    lp = P.out / "registered_nyc_S0_seed42_main"
    lp.mkdir()
    (lp / "queue_status.json").write_text(json.dumps({"status": "failed", "model": "G2", "failure_reason": "guard gate"}))
    with pytest.raises(RuntimeError, match="legacy.*approval"):
        lane.pending_commands(P)


def test_gpu_query_failure_is_unknown_and_never_kills(monkeypatch):
    monkeypatch.setattr(lane.shutil, "which", lambda _: "synthetic-query")
    monkeypatch.setattr(lane.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, "", "query failed"))
    state = lane.gpu_release_status([{"pid": 123, "uid": os.getuid(), "start_ticks": "456"}])
    assert state["gpu_release_verified"] is None and "failed" in state["gpu_release_reason"]


def test_direct_train_cannot_bypass_unfinished_child_attempt(tmp_path, monkeypatch):
    P = setup_lane(tmp_path)
    lp = P.out / "registered_nyc_S0_seed42_main"
    lp.mkdir()
    pd.DataFrame([{"dataset_id": P.ds, "split_id": P.sp, "run_id": cli.main_run("B0", 42),
                   "attempt_id": "interrupted-synthetic-child", "status": "started", "phase": "final"}]).to_csv(
                       lp / "child_attempts.csv", index=False)
    def unexpected(*_):
        pytest.fail("unfinished child bypassed via direct train")
    monkeypatch.setattr(cli, "_fit", unexpected)
    with pytest.raises(RuntimeError, match="approval"):
        cli.main(["--out", str(P.out), *command()])
