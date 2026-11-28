"""Synthetic CPU fixtures for the Astra analysis/provenance corrections."""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import make_registry
from ecr import cli, plan, reporting


def test_existing_matrix_is_checked_without_reserialization(tmp_path):
    plan.write_plans(tmp_path)
    p = tmp_path / "run_matrix.csv"
    # Semantically identical CSV with deliberately different bytes.
    df = pd.read_csv(p)
    df.to_csv(p, index=False, lineterminator="\r\n")
    before = p.read_bytes()
    plan.write_plans(tmp_path)
    assert p.read_bytes() == before
    df.loc[0, "seed"] = 999
    df.to_csv(p, index=False)
    bad = p.read_bytes()
    with pytest.raises(RuntimeError, match="run_matrix.*frozen"):
        plan.write_plans(tmp_path)
    assert p.read_bytes() == bad


@pytest.fixture
def synthetic_out(tmp_path):
    P = cli.Paths(tmp_path, "yelpchi_hotel", "S0")
    P.audit.mkdir(parents=True)
    make_registry(n=80, unlabeled=4).to_parquet(P.audit / "review_registry.parquet", index=False)
    cli.main(["--out", str(tmp_path), "plan"])
    cli.main(["--out", str(tmp_path), "prepare", "--dataset", P.ds])
    return P


def train_b0(P, *args):
    cli.main(["--out", str(P.out), "train", "--dataset", P.ds, "--split", P.sp,
              "--seed", "42", "--model", "B0", "--device", "cpu", *args])


@pytest.mark.parametrize("mutation", ["failed", "superseded", "dataset_id", "split_id", "run_id", "partition",
                                       "evaluation_eligible", "score", "nonfinite", "label", "text", "split", "plan"])
def test_common_score_reader_rejects_stale_or_mutated(synthetic_out, mutation):
    P = synthetic_out
    train_b0(P)
    rid = cli.main_run("B0", 42)
    assert cli._part_scores(P, cli.Data(P), rid, "validation") is not None
    if mutation in ("failed", "superseded"):
        p = P.split / "run_registry.csv"
        reg = pd.read_csv(p)
        reporting.append_csv(reg.iloc[[-1]].assign(status=mutation), p)
    elif mutation in ("label", "text"):
        p = P.audit / "review_registry.parquet"
        reg = pd.read_parquet(p)
        col = "label_state" if mutation == "label" else "text"
        reg.loc[0, col] = "positive" if mutation == "label" and reg.loc[0, col] != "positive" else "negative"
        reg.to_parquet(p, index=False)
    elif mutation == "split":
        p = P.split / "split_manifest.parquet"
        df = pd.read_parquet(p)
        df.loc[0, "split"] = "test" if df.loc[0, "split"] != "test" else "train"
        df.to_parquet(p, index=False)
    elif mutation == "plan":
        p = P.plan / "analysis_plan.json"
        p.write_text(p.read_text() + "\n")
    else:
        p = P.run(rid)
        df = pd.read_parquet(p)
        col = "raw_score" if mutation in ("score", "nonfinite") else mutation
        df.loc[0, col] = {"score": 9.0, "nonfinite": np.nan, "evaluation_eligible": False,
                          "partition": "context"}.get(mutation, "wrong")
        df.to_parquet(p, index=False)
    with pytest.raises((RuntimeError, AssertionError, SystemExit)):
        cli._part_scores(P, cli.Data(P), rid, "validation")


def test_unknown_score_refused_before_fit(synthetic_out, monkeypatch):
    P = synthetic_out
    p = P.run(cli.main_run("B0", 42))
    p.parent.mkdir()
    p.write_bytes(b"unknown existing artifact")
    calls = []
    def fit(*args):
        calls.append(True)
        return cli._b0(args[2], 42)
    monkeypatch.setattr(cli, "_fit", fit)
    with pytest.raises(RuntimeError, match="unknown|provenance"):
        train_b0(P)
    assert not calls and p.read_bytes() == b"unknown existing artifact"


def test_verified_completion_reuses_without_fit(synthetic_out, monkeypatch):
    P = synthetic_out
    train_b0(P)
    before = (P.split / "run_registry.csv").read_bytes()
    def unexpected(*_):
        pytest.fail("verified completed run must not refit")
    monkeypatch.setattr(cli, "_fit", unexpected)
    train_b0(P)
    assert (P.split / "run_registry.csv").read_bytes() == before


def test_full_model_manifest_gate(synthetic_out, monkeypatch):
    P = synthetic_out
    p = P.plan / "model_manifest.json"
    spec = json.loads(p.read_text())
    spec["training"]["checkpoint_rule"] = "wrong objective"
    p.write_text(json.dumps(spec))
    def unexpected(*_):
        pytest.fail("manifest mismatch reached fit")
    monkeypatch.setattr(cli, "_fit", unexpected)
    with pytest.raises(SystemExit, match="model_manifest"):
        train_b0(P)


def test_started_record_precedes_fit_and_requires_scoped_retry(synthetic_out, monkeypatch):
    P = synthetic_out
    def interrupted(*_):
        reg = pd.read_csv(P.split / "run_registry.csv")
        assert reg.iloc[-1].status == "started"
        assert reg.iloc[-1].attempt_id
        raise KeyboardInterrupt("synthetic interruption")
    monkeypatch.setattr(cli, "_fit", interrupted)
    with pytest.raises(KeyboardInterrupt):
        train_b0(P)
    with pytest.raises(RuntimeError, match="approval"):
        train_b0(P)


def test_checkpoint_extras_bound_when_available(synthetic_out, monkeypatch):
    P = synthetic_out
    from ecr.models import checkpoints as CP
    def synthetic_fit(a, P, d, rec):
        bundle = CP.publish(P.split / 'synthetic_checkpoint', 'selected',
                            {'scope': 'synthetic CPU fixture'},
                            lambda p: (p / 'fixture.bin').write_bytes(b'synthetic fixture'), 'fixture.bin')
        scores, extra, logs, st = cli._b0(d, a.seed)
        return scores, {**extra, **bundle}, logs, st
    monkeypatch.setattr(cli, "_fit", synthetic_fit)
    train_b0(P)
    rid = cli.main_run("B0", 42)
    assert cli._part_scores(P, cli.Data(P), rid, "test") is not None
    cp = cli.latest_run(P, rid)['checkpoint']
    from pathlib import Path
    Path(cp).write_bytes(b"mutated synthetic fixture")
    with pytest.raises((RuntimeError, ValueError), match="checkpoint"):
        cli._part_scores(P, cli.Data(P), rid, "test")


def test_selection_pins_exact_validation_inputs(synthetic_out, monkeypatch):
    P = synthetic_out
    cli.main(["--out", str(P.out), "train", "--dataset", P.ds, "--seed", "42", "--model", "B1", "--device", "cpu", "--tune"])
    cli.main(["--out", str(P.out), "train", "--dataset", P.ds, "--seed", "42", "--model", "B1", "--device", "cpu"])
    cli.main(["--out", str(P.out), "select", "--dataset", P.ds, "--seed", "42", "--reduced-pool"])
    sel = json.loads((P.seed(42) / "selection.json").read_text())
    assert cli.policy_test_scores(P, cli.Data(P), sel)
    assert "validation_binding" in sel
    # Even a replacement score with newly consistent producer metadata cannot change a frozen selection.
    rid = cli.main_run("B1", 42)
    p = P.run(rid)
    df = pd.read_parquet(p)
    df["raw_score"] = -df.raw_score
    df.to_parquet(p, index=False)
    mp = p.with_suffix(".manifest.json")
    man = json.loads(mp.read_text())
    man.update(score_sha256=cli.C.file_sha256(p), score_content_sha256=cli.F.array_hash(df.raw_score.to_numpy()))
    reporting.write_json(man, mp)
    rec = cli.latest_run(P, rid)
    rec.update(producer_sha256=cli.C.file_sha256(mp), score_sha256=man["score_sha256"])
    reporting.append_csv(pd.DataFrame([rec]), P.split / "run_registry.csv")
    assert cli._part_scores(P, cli.Data(P), rid, "validation") is not None
    with pytest.raises(RuntimeError, match="selection.*binding"):
        cli.policy_test_scores(P, cli.Data(P), sel)
