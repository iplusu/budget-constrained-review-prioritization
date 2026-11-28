"""The bounded NYC/S0/seed42 main lane reuses the registered CLI."""
import pandas as pd
import pytest
from pathlib import Path
from conftest import make_registry

from ecr import cli, lane


def test_cpu_lane_child_and_backup_work_without_nvidia_smi(tmp_path, monkeypatch):
    cli.main(["--out", str(tmp_path), "plan"])
    audit = tmp_path / "yelpnyc/audit"
    audit.mkdir(parents=True)
    make_registry(n=80, dataset_id="yelpnyc", unlabeled=4).to_parquet(audit / "review_registry.parquet", index=False)
    cli.main(["--out", str(tmp_path), "prepare", "--dataset", "yelpnyc"])
    command = ["train", "--dataset", "yelpnyc", "--split", "S0", "--seed", "42", "--model", "B0", "--device", "cpu"]
    monkeypatch.setattr(lane, "pending_commands", lambda _: [command])
    monkeypatch.setattr(lane.shutil, "which", lambda _: None)
    P = cli.Paths(tmp_path, "yelpnyc", "S0")
    (P.split / "tuning/scores").mkdir(parents=True)
    backup = tmp_path / "backup"
    lane.run_lane(P, backup)
    state = lane.json.loads((tmp_path / "registered_nyc_S0_seed42_main/queue_status.json").read_text())
    snapshot = Path(state["backup_snapshot"])
    lane.verify_backup(snapshot)
    assert (snapshot / "run_registry.csv").read_bytes() == (P.split / "run_registry.csv").read_bytes()
    assert state["status"] == "LANE_FINISHED" and state["child_pid"] is None
    assert "unavailable" in (tmp_path / "registered_nyc_S0_seed42_main/cleanup.log").read_text()


def test_lane_skips_only_verified_success_and_never_retries_failure(tmp_path):
    cli.main(["--out", str(tmp_path), "plan"])
    audit = tmp_path / "yelpnyc/audit"
    audit.mkdir(parents=True)
    make_registry(n=80, dataset_id="yelpnyc", unlabeled=4).to_parquet(audit / "review_registry.parquet", index=False)
    cli.main(["--out", str(tmp_path), "prepare", "--dataset", "yelpnyc"])
    cli.main(["--out", str(tmp_path), "train", "--dataset", "yelpnyc", "--seed", "42", "--model", "B0", "--device", "cpu"])
    P = cli.Paths(tmp_path, "yelpnyc", "S0")
    commands = lane.pending_commands(P)
    assert len(commands) == 19  # nine searches, each followed by a separate frozen-setting final fit
    models = [a[a.index("--model") + 1] for a in commands]
    assert "B0" not in models and set(models) == set(cli.C.MODEL_ORDER) - {"B0"}
    for m in set(models) - {"B2"}:
        pair = [a for a in commands if a[a.index("--model") + 1] == m]
        assert len(pair) == 2 and "--tune" in pair[0] and "--tune" not in pair[1]
    for a in commands:
        assert a[:5] == ["train", "--dataset", "yelpnyc", "--split", "S0"]
    p = P.split / "run_registry.csv"
    rows = pd.read_csv(p)
    rows = pd.concat([rows, rows.iloc[[-1]].assign(status="failed", failure_reason="fixture")])
    rows.to_csv(p, index=False)
    with pytest.raises(RuntimeError, match="failed.*approval"):
        lane.pending_commands(P)
    rows[rows.status != "failed"].to_csv(p, index=False)
    P.run(cli.main_run("B0", 42)).unlink()
    with pytest.raises(RuntimeError, match="completed.*artifact"):
        lane.pending_commands(P)
