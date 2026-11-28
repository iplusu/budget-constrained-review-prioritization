"""Registered completion is dataset/split specific, not a global run-id lookup."""
import pandas as pd
from conftest import make_registry

from ecr import cli, plan


def test_report_never_credits_other_datasets_or_superseded_success(tmp_path):
    cli.main(["--out", str(tmp_path), "plan"])
    audit = tmp_path / "yelpnyc/audit"
    audit.mkdir(parents=True)
    make_registry(n=80, dataset_id="yelpnyc", unlabeled=4).to_parquet(audit / "review_registry.parquet", index=False)
    cli.main(["--out", str(tmp_path), "prepare", "--dataset", "yelpnyc"])
    cli.main(["--out", str(tmp_path), "train", "--dataset", "yelpnyc", "--seed", "42", "--model", "B0", "--device", "cpu"])

    for failed in (False, True):
        if failed:
            p = tmp_path / "yelpnyc/S0/run_registry.csv"
            rows = pd.read_csv(p)
            rows = pd.concat([rows, rows.iloc[[-1]].assign(status="failed", failure_reason="fixture failure")])
            rows.to_csv(p, index=False)
        try:
            cli.main(["--out", str(tmp_path), "report"])
        except SystemExit as e:
            assert "resample first" in str(e)
        status = pd.read_csv(tmp_path / "report/run_matrix_status.csv")
        done = status[status.completion_status == "completed"]
        assert len(done) == (0 if failed else 1)
        if not failed:
            assert done.dataset_id.tolist() == ["yelpnyc"] and done.split_id.tolist() == ["S0"]
        assert len(status) == len(plan.run_matrix()) == 741
        costs = pd.read_csv(tmp_path / "report/compute_costs.csv")
        assert len(costs) == (0 if failed else 1)
