"""Completeness and comparison identity checks, using synthetic CPU inputs only."""
import json

import numpy as np
import pandas as pd
import pytest

from ecr import cli, plan, reporting
from test_analysis_provenance import synthetic_out


def test_context_specs_cannot_form_success_only_seed_mean(synthetic_out):
    P = synthetic_out
    for m in cli.C.CONTEXT_MODELS:
        for level in ("CFULL", "C0"):
            p = P.run(cli.run_id(m, "main" if level == "CFULL" else "controlled_retention", level, seed=42))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
    with pytest.raises(RuntimeError, match="incomplete|seed"):
        cli.context_specs(P, [42])


def contrast_rows():
    return pd.DataFrame([dict(dataset_id="yelpnyc", split_id="S0", contrast_id="CTX_FULL_NONE",
                             graph=g, first=g, comparator=c, metric="precision", budget="0.01",
                             first_runs=json.dumps({42: [cli.main_run(g, 42)]}),
                             comparator_runs=json.dumps({42: [cli.main_run(c, 42)]}),
                             mean_difference=0.02, seed_ids="[42]", mask_ids='["deterministic"]',
                             n_masks=1, n_seeds=1, scope="controlled_retention", selection_scope="full_registered_pool",
                             levels='["CFULL", "C0"]',
                             **{f"{s}_{k}": v for s in cli.C.BOOTSTRAP_SCHEMES for k, v in
                                (("lo", 0.01), ("hi", 0.03), ("n_valid", 2))})
                         for g in ("G1", "G2") for c in ("B5", "B6")])


def test_cross_dataset_summary_preserves_exact_contrast_identity():
    source = contrast_rows()
    got = reporting.cross_dataset_summary(source)
    for c in ("graph", "first", "comparator", "split_id", "first_runs", "comparator_runs", "selection_scope",
              "seed_ids", "mask_ids", "levels"):
        assert c in got
    assert len(got.drop_duplicates()) == 4
    assert set(zip(got.graph, got.comparator)) == {(g, c) for g in ("G1", "G2") for c in ("B5", "B6")}


def test_graph_costs_never_mix_dataset_or_incomplete_boundaries():
    c = contrast_rows().iloc[[0]].assign(contrast_id="GRAPH_G1_B5", first=cli.main_run("G1", 42),
                                      comparator=cli.main_run("B5", 42), levels='["CFULL"]')
    rows = []
    for ds, g, b in (("yelpnyc", 10.0, 5.0), ("yelpchi_hotel", 1000.0, 10.0)):
        for m, value in (("G1", g), ("B5", b)):
            rows.append({**cli.run_identity(cli.Paths("unused", ds, "S0"), cli.main_run(m, 42)),
                         "runtime_s": value, "peak_mem_GB": value, "status": "completed",
                         "hardware": "synthetic CPU fixture", "timing_boundary": "same measured fixture scope",
                         "preprocessing_s": 1.0, "context_summary_s": 1.0, "graph_construction_s": 1.0,
                         "train_s": value, "inference_s": 1.0})
    costs = pd.DataFrame(rows)
    value = reporting.graph_value_assessment(c, costs).iloc[0]
    assert value.added_time_s == 5.0
    assert value.added_memory_GB == 5.0
    costs.loc[0, "inference_s"] = np.nan
    value = reporting.graph_value_assessment(c, costs).iloc[0]
    assert pd.isna(value.added_time_s) and value.cost_reason
    # A historical successful cost cannot survive a latest failed attempt.
    costs = pd.concat([costs.fillna(1), costs.iloc[[0]].assign(status="failed")])
    value = reporting.graph_value_assessment(c, costs).iloc[0]
    assert pd.isna(value.added_time_s) and value.cost_reason


def synthetic_matrix(P, monkeypatch):
    """Execute producer/selection with an explicitly synthetic CPU score generator."""
    from ecr.models import checkpoints as CP
    def fit(a, P, d, rec):
        seed = [a.seed, cli.C.MODEL_ORDER.index(a.model), list(cli.C.RETENTION_LEVELS).index(a.level), a.mask_seed or 0]
        scores = np.random.default_rng(seed).normal(size=len(d.ids))
        settings = cli._setting_for(a, P, a.model)
        extra = {"artifact_scope": "synthetic CPU fixture", "val_AP": cli.E.average_precision(
            d.y[d.idx["validation"]], scores[d.idx["validation"]])}
        if a.model != "B0":
            # Native verified array fixture, not a claim of trained neural weights.
            extra.update(CP.publish(P.split / 'checkpoints' / rec['run_id'], 'selected',
                {'scope': 'synthetic score generator', 'config_hash': rec['config_hash']},
                lambda p: np.save(p / 'scores.npy', scores), 'scores.npy'))
        if a.model == "B2":
            P.seed(a.seed).mkdir(parents=True, exist_ok=True)
            T = np.random.default_rng(a.seed).normal(size=(len(d.ids), cli.C.ENCODER["dim"])).astype(np.float32)
            np.save(P.seed(a.seed) / "T.npy", T)
            extra['feature_hash'] = cli.F.array_hash(T)
            reporting.write_json({**cli.t_dependencies(P, d, a.seed), "T_sha256": extra['feature_hash'],
                'producer': {'identity': cli.run_identity(P, rec['run_id']), 'attempt_id': rec['attempt_id'],
                             'checkpoints': cli.checkpoint_hashes(extra)}}, P.seed(a.seed) / "T_manifest.json")
        log = [{'config_id': f'{a.model}_cfg{i:02d}', 'val_AP': extra['val_AP'], 'selected': i == 0}
               for i in range(len(settings))] if a.tune else []
        return scores, extra, log, settings[0]
    monkeypatch.setattr(cli, "_fit", fit)
    cli.main(["--out", str(P.out), "retention", "--dataset", P.ds, "--split", P.sp])
    rows = cli.registered_matrix(P)
    rows = pd.concat([rows[rows.model_id == "B2"], rows[rows.model_id != "B2"]])
    for r in rows.itertuples():
        if r.model_id not in ('B0', 'B2') and cli.latest_run(P, cli.run_id(r.model_id, 'tuning')) is None:
            cli.main(['--out', str(P.out), 'train', '--dataset', P.ds, '--split', P.sp,
                      '--seed', '42', '--model', r.model_id, '--device', 'cpu', '--tune'])
        args = ["--out", str(P.out), "train", "--dataset", P.ds, "--split", P.sp, "--seed", str(r.seed),
                "--model", r.model_id, "--level", r.retention_id, "--representation", r.representation,
                "--pathway", r.pathway, "--device", "cpu"]
        if r.retention_id == "CP":
            args += ["--mask-seed", str(int(r.mask_seed))]
        cli.main(args)
    for seed in sorted(rows.seed.unique()):
        cli.main(["--out", str(P.out), "select", "--dataset", P.ds, "--split", P.sp, "--seed", str(seed),
                  *(["--reduced-pool"] if P.sp != "S0" else [])])


@pytest.mark.parametrize("split_id", ["S0", "S1"])
def test_complete_synthetic_analysis_and_fail_closed_replay(synthetic_out, monkeypatch, split_id):
    P = cli.Paths(synthetic_out.out, synthetic_out.ds, split_id)
    if split_id != "S0":
        cli.main(["--out", str(P.out), "prepare", "--dataset", P.ds, "--split", P.sp])
    synthetic_matrix(P, monkeypatch)
    args = ["--out", str(P.out), "resample", "--dataset", P.ds, "--split", P.sp,
            "--replicates", "2", "--stability-replicates", "0"]
    cli.main(args)
    out = P.split / "resample"
    summary = pd.read_csv(out / "contrast_summary.csv", keep_default_na=False)
    context = pd.read_csv(out / "context_contrasts.csv", keep_default_na=False)
    seeds = sorted(map(int, cli.registered_matrix(P).seed.unique()))
    assert summary.n_seeds.eq(len(seeds)).all()
    assert all(json.loads(s) == seeds for s in summary.seed_ids)
    assert context[context.contrast_id == "CTX_FULL_NONE"].n_masks.eq(1).all()
    if P.sp == "S0":
        assert context[context.contrast_id == "CTX_GAP_CP"].n_masks.eq(3).all()
    else:
        assert set(summary.selection_scope) == {"reduced_pool_sensitivity"}
        assert not context.contrast_id.str.contains("PARTIAL|CP").any()
    refs = json.loads(summary.iloc[0].run_policy_refs)
    assert set(refs) == set(map(str, seeds))
    d = cli.Data(P)
    expected = np.mean([cli.E.average_precision(d.y[d.idx["test"]], cli._part_scores(P, d, cli.main_run("B4a", s), "test"))
                        - cli.E.average_precision(d.y[d.idx["test"]], cli._part_scores(P, d, cli.main_run("D0", s), "test"))
                        for s in seeds])
    observed = summary[(summary.contrast_id == "INFO_RA") & (summary.metric == "AP")].mean_difference.item()
    assert observed == pytest.approx(expected)
    before = (out / "contrast_summary.csv").read_bytes()
    (P.seed(seeds[-1]) / "selection.json").unlink()
    with pytest.raises(RuntimeError, match="incomplete.*seed"):
        cli.main(args)
    assert (out / "contrast_summary.csv").read_bytes() == before
    dependency = cli.latest_run(P, cli.main_run("B2", seeds[0]))
    reporting.append_csv(pd.DataFrame([{**dependency, "status": "failed"}]), P.split / "run_registry.csv")
    with pytest.raises(RuntimeError, match="failed"):
        cli._part_scores(P, d, cli.main_run("B5", seeds[0]), "test")
