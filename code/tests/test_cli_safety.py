"""CLI production-safety gates on a synthetic registry (CPU only; no torch/transformers)."""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import make_registry
from ecr import cli

DS, SP = "yelpchi_hotel", "S0"


def run(out, *args):
    cli.main(["--out", str(out), *args])


def train(out, model, seed, *extra):
    run(out, "train", "--dataset", DS, "--split", SP, "--seed", str(seed), "--model", model, "--device", "cpu", *extra)


def last_run(out):
    return pd.read_csv(out / DS / SP / "run_registry.csv").iloc[-1]


@pytest.fixture
def out(tmp_path):
    (tmp_path / DS / "audit").mkdir(parents=True)
    make_registry().to_parquet(tmp_path / DS / "audit" / "review_registry.parquet", index=False)
    run(tmp_path, "plan")
    run(tmp_path, "prepare", "--dataset", DS, "--split", SP)
    return tmp_path


# --- 1. SystemExit / KeyboardInterrupt inside _fit are recorded as failed --------------------------------
def test_missing_frozen_setting_recorded_failed(out):
    with pytest.raises(SystemExit, match="no frozen setting"):
        train(out, "B3", 43)
    r = last_run(out)
    assert r.status == "failed" and r.failure_reason.startswith("SystemExit: B3: no frozen setting")


def test_missing_T_cache_recorded_failed(out):
    run(out, "retention", "--dataset", DS, "--split", SP)
    with pytest.raises(SystemExit, match="T cache"):
        train(out, "B4b", 42, "--tune")
    r = last_run(out)
    assert r.status == "failed" and r.failure_reason.startswith("SystemExit: T cache")


def test_keyboard_interrupt_recorded_failed(out, monkeypatch):
    def interrupted(*_):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "_fit", interrupted)
    with pytest.raises(KeyboardInterrupt):
        train(out, "B0", 42)
    assert last_run(out).status == "failed"


# --- 2. context-dependent fits require passed retention checks and the exact saved mask hash -------------
def _ret(out):
    return cli.Paths(out, DS, SP), out / DS / SP / "retention"


def test_masks_for_fails_closed_without_retention(out):
    P, R = _ret(out)
    with pytest.raises(SystemExit, match="retention"):
        cli.masks_for(P, cli.Data(P), "CFULL", None)
    run(out, "retention", "--dataset", DS, "--split", SP)
    (R / "context_checks.json").unlink()  # manifest alone must not permit execution
    with pytest.raises(SystemExit, match="retention"):
        cli.masks_for(P, cli.Data(P), "CFULL", None)


def test_masks_for_gates(out):
    run(out, "retention", "--dataset", DS, "--split", SP)
    P, R = _ret(out)
    d = cli.Data(P)
    for level, ms in (("C0", None), ("CFULL", None), ("CP", 260102)):  # valid path
        m = cli.masks_for(P, d, level, ms)
        assert m["author"].dtype == bool and len(m["business"]) == len(d.ids)
    ck, mf = R / "context_checks.json", R / "context_mask_manifest.json"
    good_ck, good_mf = ck.read_text(), mf.read_text()

    ck.write_text(json.dumps({**json.loads(good_ck), "passed": False}))
    with pytest.raises(SystemExit, match="passed"):
        cli.masks_for(P, d, "CFULL", None)
    ck.write_text(good_ck)

    rows = json.loads(good_mf)
    mf.write_text(json.dumps([r for r in rows if r["mask_id"] != "m260102"]))  # absent selected mask
    with pytest.raises(SystemExit, match="m260102"):
        cli.masks_for(P, d, "CP", 260102)
    cli.masks_for(P, d, "CP", 260101)  # other masks unaffected

    stale = [{**r, "edge_hash": "0" * 64} if r["level"] == "CFULL" else r for r in rows]
    mf.write_text(json.dumps(stale))
    with pytest.raises(RuntimeError, match="stale"):
        cli.masks_for(P, d, "CFULL", None)
    with pytest.raises(RuntimeError, match="stale"):  # a downstream fit stops before any model import
        train(out, "B3", 42, "--tune")
    assert last_run(out).status == "failed"


# --- 3. T cache: one validated read path; B2 never overwrites an existing cache ------------------------
def _write_T(P, d, seed, T, **forge):
    sd = P.seed(seed)
    sd.mkdir(parents=True, exist_ok=True)
    np.save(sd / "T.npy", T)
    man = {**cli.t_dependencies(P, d, seed), "T_sha256": cli.F.array_hash(T), **forge}
    (sd / "T_manifest.json").write_text(json.dumps(man))


def test_T_cache_validation(out):
    P = cli.Paths(out, DS, SP)
    d = cli.Data(P)
    n = len(d.ids)
    T = np.random.default_rng(0).standard_normal((n, 768)).astype(np.float32)
    T[0] = 0.0  # an all-zero row is a legitimate feature value
    _write_T(P, d, 43, T)
    assert np.array_equal(cli.load_T(P, d, 43), T)
    man = json.loads((P.seed(43) / "T_manifest.json").read_text())
    assert man["shape"] == [n, 768] and man["dtype"] == "float32" and man["population"] == "full_context"

    with pytest.raises(SystemExit, match="T cache missing"):
        cli.load_T(P, d, 44)
    _write_T(P, d, 44, T, optimization_seed=43)  # forged seed
    with pytest.raises(RuntimeError, match="optimization_seed"):
        cli.load_T(P, d, 44)
    _write_T(P, d, 44, T, cohort_membership_sha256="0" * 64)  # stale cohort
    with pytest.raises(RuntimeError, match="cohort_membership_sha256"):
        cli.load_T(P, d, 44)
    np.save(P.seed(43) / "T.npy", T[::-1])  # row-permuted array, manifest unchanged
    with pytest.raises(RuntimeError, match="T_sha256"):
        cli.load_T(P, d, 43)
    _write_T(P, d, 45, T[:-1])  # incomplete (manifest forged to match the array)
    with pytest.raises(RuntimeError, match="finite float32"):
        cli.load_T(P, d, 45)
    bad = T.copy()
    bad[3, 5] = np.nan
    _write_T(P, d, 45, bad)
    with pytest.raises(RuntimeError, match="finite float32"):
        cli.load_T(P, d, 45)
    _write_T(P, d, 46, T)
    (P.seed(46) / "T_manifest.json").unlink()
    with pytest.raises(SystemExit, match="T cache missing"):
        cli.load_T(P, d, 46)
    _write_T(P, d, 46, T)
    with open(P.plan / "analysis_plan.json", "a") as f:  # stale frozen plan
        f.write("\n")
    with pytest.raises(RuntimeError, match="analysis_plan_sha256"):
        cli.load_T(P, d, 46)


def test_B2_refuses_existing_T_cache(out):
    sd = cli.Paths(out, DS, SP).seed(42)
    sd.mkdir(parents=True)
    np.save(sd / "T.npy", np.zeros((1, 768), np.float32))
    with pytest.raises(SystemExit, match="already exist"):
        train(out, "B2", 42)
    assert last_run(out).status == "failed"
    assert np.load(sd / "T.npy").shape == (1, 768)  # untouched


def test_plan_records_actual_model_training_spec(out):
    p = out / "plan" / "model_manifest.json"
    assert p.exists(), "model_manifest must precede training"
    spec = json.loads(p.read_text())
    assert spec["checkpoint_rule"] == cli.C.TRAINING["checkpoint_rule"]
    assert spec["class_weight"] == cli.C.TRAINING["class_weight"]
    assert spec["graph_tensor_spec"] == cli.G.GRAPH_SPEC
    assert spec["models"]["G1"]["numeric_precision"] == cli.C.TRAINING["precision"]
    assert spec["models"]["G2"]["numeric_precision"] == cli.C.TRAINING["precision"]
    assert spec["models"]["B2"]["numeric_precision"] == "fp16 autocast on GPU"
    assert spec["models"]["B5"]["numeric_precision"] == "fp16 autocast on GPU"
    assert spec["training"]["gnn"]["max_epochs"] == 100
    assert spec["training"]["gnn"]["patience"] == 10


def test_tuning_freezes_settings_before_final_seed_run(out, monkeypatch):
    run(out, "retention", "--dataset", DS, "--split", SP)
    original = cli._settings
    train(out, "B3", 42, "--tune")
    P = cli.Paths(out, DS, SP)
    assert last_run(out).status == "tuning_completed"
    assert last_run(out).evaluation_regime == "tuning"
    assert not P.run(cli.main_run("B3", 42)).exists()
    assert json.loads((P.split / "tuning/frozen_settings.json").read_text())["B3"] in cli.C.LGBM_SETTINGS
    train(out, "B3", 42)
    assert last_run(out).status == "completed" and P.run(cli.main_run("B3", 42)).exists()
    assert len(pd.read_csv(P.split / "tuning/tuning_log.csv")) == len(original("B3"))
    saved = next((P.split / "tuning/scores").glob("*.parquet"))
    before = saved.read_bytes()
    monkeypatch.setattr(cli, "_settings", lambda m: original(m)[1:2])
    with pytest.raises(SystemExit, match="model_manifest"):
        train(out, "B3", 42, "--tune")
    assert saved.read_bytes() == before


def test_run_records_actual_source_commit(out):
    from subprocess import check_output
    train(out, "B0", 42)
    actual = check_output(["git", "-C", str(cli.C.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    assert json.loads(last_run(out).environment)["code_commit"] == actual


@pytest.mark.parametrize("missing", [True, False])
def test_train_requires_matching_model_manifest(out, missing):
    p = out / "plan" / "model_manifest.json"
    if missing:
        p.unlink()
    else:
        spec = json.loads(p.read_text())
        spec["models"]["B0"]["numeric_precision"] = "wrong"
        p.write_text(json.dumps(spec))
    with pytest.raises(SystemExit, match="model_manifest"):
        train(out, "B0", 42)


def test_ledger_append_preserves_prior_metric_bits(tmp_path):
    import csv
    from ecr import reporting
    p = tmp_path / "ledger.csv"
    value = 0.10332754225406003
    reporting.append_csv(pd.DataFrame({"run_id": ["first"], "val_AP": [value]}), p)
    reporting.append_csv(pd.DataFrame({"run_id": ["second"], "val_AP": [0.2], "extra": [1]}), p)
    with p.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and float(rows[0]["val_AP"]) == value


@pytest.mark.parametrize("suffix,method", [("csv", "to_csv"), ("parquet", "to_parquet"), ("json", "write_text")])
def test_failed_artifact_write_keeps_previous_file(tmp_path, monkeypatch, suffix, method):
    from pathlib import Path
    from ecr import reporting
    p = tmp_path / f"artifact.{suffix}"
    df = pd.DataFrame({"value": [1]})
    put = (lambda: reporting.write_json({"value": 1}, p)) if suffix == "json" else (lambda: reporting.write(df, p))
    put()
    before = p.read_bytes()

    def fail(self, target=None, *args, **kwargs):
        if suffix == "json":
            self.write_bytes(b"partial-write")
        else:
            assert target is not None
            Path(target).write_bytes(b"partial-write")
        raise OSError("interrupted artifact write")

    monkeypatch.setattr(Path if suffix == "json" else pd.DataFrame, method, fail)
    with pytest.raises(OSError, match="interrupted artifact write"):
        put()
    assert p.read_bytes() == before


def test_concurrent_ledger_appends_keep_both_rows(tmp_path, monkeypatch):
    import multiprocessing
    import time
    from ecr import reporting
    p = tmp_path / "ledger.csv"
    reporting.append_csv(pd.DataFrame({"run_id": ["initial"]}), p)
    original = reporting.write

    def slow_write(*args, **kwargs):
        time.sleep(0.05)
        return original(*args, **kwargs)

    monkeypatch.setattr(reporting, "write", slow_write)
    ctx = multiprocessing.get_context("fork")
    ready = ctx.Barrier(2)

    def append(name):
        ready.wait(timeout=5)
        reporting.append_csv(pd.DataFrame({"run_id": [name]}), p)

    children = [ctx.Process(target=append, args=(n,)) for n in ("first", "second")]
    try:
        for child in children:
            child.start()
        for child in children:
            child.join(timeout=5)
            assert child.exitcode == 0
        assert set(pd.read_csv(p).run_id) == {"initial", "first", "second"}
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join()
