# Budget-constrained review prioritization: reproducibility artifact

This repository holds the code, frozen analysis plans, run manifests, aggregated reports, and table/figure
scripts for a protocol-frozen comparison of flat and typed graph message passing against static-summary
comparators for ranking suspicious reviews under fixed inspection budgets on three Yelp datasets
(YelpNYC, YelpCHI-Restaurant, YelpCHI-Hotel).

## Layout

| Path | Content |
|---|---|
| `code/` | The `ecr` pipeline package (`src/ecr`), its test suite, `pyproject.toml`, the study protocol (`protocol/protocol_v1_1.txt`), and Phase 1 records (`phase1/decision_log.csv`, `phase1/data_manifest.csv`, `phase1/run_matrix.csv`). `code/PIPELINE.md` documents every CLI stage. |
| `code_revisions/` | Unified diffs that relate the code revisions used in production (see *Code revisions*). |
| `plan_snapshots/main/`, `plan_snapshots/hotel/` | The two frozen plan snapshots (`analysis_plan.json`, `context_plan.json`, `explanation_plan.json`, `model_manifest.json`, `run_matrix.csv`) of the two production run roots. `plan_snapshots/data_manifest.json` is the input-file manifest recorded at run time. |
| `AMENDMENTS.md` | Documented protocol amendments (resource caps, all fixed before any affected outcome). |
| `report_v13/` | The five aggregated report files produced by `ecr report` on the canonical merged run root: `compute_costs.csv`, `cross_dataset_summary.csv`, `graph_value_assessment.csv`, `run_completeness.csv`, `run_matrix_status.csv`. |
| `analysis/data/` | Per-seed ranking, budget, policy, and fusion metrics plus cohort manifests, collected from every `<dataset>/<split>/seed<k>/` directory by `analysis/scripts/collect_metrics.py`. |
| `analysis/per_seed/` | Per-seed `ranking_metrics.csv`, `budget_metrics.csv`, `condition_metrics.csv`, `fusion_selection.csv`, `policy_selection.csv`, `queue_overlap.csv`, `queue_turnover.csv` (S0, seeds 42–46) and `selection.json` (all splits). |
| `analysis/scripts/make_tables.py` | Generates all manuscript tables (`analysis/tables/*.tex`, written at run time), figure data (`analysis/figdata/*.dat`), and `analysis/numbers.json`. |
| `analysis/compute_revision_numbers.py` | Computes the numbers added in the revision (B3 budget means cross-checked against the table and figure, B2 diagnostics, fusion-weight and policy counts) into `analysis/revision_numbers.json`; asserts that every pre-existing figure value reproduces at five decimals. |

## Code revisions

The canonical code tree is the `ecr` package at commit `9e88d4b6` (G2/HGT full-precision message-pass fix).
`code/` is a snapshot of the tracked files of that commit, with raw data, data samples, and internal working
notes removed.

- `9e88d4b6` is a direct child of commit `5921a1b4`.
- Production runs that record `environment.code_commit = 5921a1b4` were produced by a working tree at
  `5921a1b4` with uncommitted edits (gradient-norm clipping in the MLP and graph trainers, 32 GiB per-process
  GPU memory fraction, 35 GiB VRAM gate). Those edits are `code_revisions/5921a1b_to_gradclip_tree.diff`.
- `9e88d4b6` commits those edits and adds (i) an fp32 HGT message pass that removes an fp16 attention-logit
  overflow and (ii) a provenance rule that accepts score files from the `5921a1b4` working tree only when their
  recorded dependency map matches that tree exactly. Difference from the working tree:
  `code_revisions/gradclip_tree_to_9e88d4b.diff`; full difference from `5921a1b4`:
  `code_revisions/5921a1b_to_9e88d4b.diff`. The decision is recorded as `HGT_FIX_20261030` in
  `code/phase1/decision_log.csv`.
- Runs per recorded commit (`report_v13/compute_costs.csv`, 741 runs): YelpNYC 226 × `5921a1b4`, 21 × `9e88d4b6`;
  YelpCHI-Restaurant 247 × `9e88d4b6`; YelpCHI-Hotel 210 × `5921a1b4`, 37 × `9e88d4b6`.
  Among the S0 HGT (G2) runs, YelpCHI-Restaurant seeds 42–46 and YelpNYC seed 45 use `9e88d4b6`.

The queue driver and watchdog that scheduled runs on the GPU hosts are operations scripts and are omitted; their
only effect on fitted models is the per-process memory caps documented in `AMENDMENTS.md`.

## Frozen plans

Production ran in two run roots that share one run matrix and one model manifest. The two `analysis_plan.json`
files differ only in their `freeze_timestamp` (three seconds apart), and the two `context_plan.json` files likewise.

| File | SHA-256 as frozen (recorded in run manifests) | SHA-256 of the published file |
|---|---|---|
| `main/analysis_plan.json` | `f3889ae7c18a633e09288647bf0041563ac7dfae05115fc1a154ab994ebb320c` | `971c56135603b711e274a74040affc9123ad8e7cb7da70543e136d031f8aa2a3` |
| `hotel/analysis_plan.json` | `ac5c44ac1fb72977cbfe2450c60297ecb5b0958401c8ea6717dbaf961b49d375` | `bc7a9e878e2aa75908a36fc7ec55a822cdf8b5056f20a82ea48974a20977e3e3` |
| `main/context_plan.json` | `deb949743e7b6c44b739b0d9b035a5198f3272b753029e84965fcb0680e7fb86` | same |
| `hotel/context_plan.json` | `54c365ad8c5a7cdfacc63401bb67c9bf3fd047fd3e01e388b631361f4cb2ecc4` | same |
| `main/explanation_plan.json` | `282c5e6a37c3f2eb079b1559872499da1b8989005484629b33ceda81a64fac7c` | same |
| `hotel/explanation_plan.json` | `f68a66568f2db46aa6ee5715f29f6a47bfdffcd9a0cf93d882c8bf0290f78ea8` | same |
| `*/model_manifest.json` | `2262e1a0655458debbc65f25eebc4b59e0387bdcb7a5d93da8f32873b50007f3` | same |
| `*/run_matrix.csv` | `52de0218849879cd17ff923be7366a2a5dcec2f8b6822ff249bf8ad3c7a446a4` | same |

The two `analysis_plan.json` files carry anonymized host labels in their `resources` and `prior_exposure` fields
(see *Anonymization*), which accounts for the second hash column.

## Data

Raw review files are not redistributed. The pipeline reads them from `$ECR_DATA_ROOT` at the relative paths and
SHA-256 values in `code/src/ecr/config.py` (`SOURCES`) and `code/phase1/data_manifest.csv`.

- **YelpNYC** (Rayana and Akoglu, KDD 2015): obtain from https://shebuti.com/yelpnyc-dataset/. The pipeline uses a
  canonical file (`yelpnyc_canonical.csv.gz`, 359,052 rows, SHA-256 `06f20abe…6921e6f`) in which the working
  file's `pseudo_user_<N>_<k>` identifiers are decoded to `u_<N>` in a `real_user` column; the derivation and its
  verification are recorded as decision `RESOLVE_6` in `code/phase1/decision_log.csv`.
- **YelpCHI-Restaurant** (788,469 rows, SHA-256 `02d9ca69…80f61e`) and **YelpCHI-Hotel** (688,328 rows,
  SHA-256 `14b752f7…250928600`): source and sharing terms await confirmation by the authors, matching the current
  manuscript.

## Reproduction

### 1. Environment

```bash
cd code
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[gpu,io,test]"   # numpy 1.26.4, pandas 2.2.3, lightgbm>=4.5, torch 2.7.0, torch_geometric 2.6.1, transformers 4.46.3
```

Production used one NVIDIA H100 NVL (96 GB) per job with fp16 autocast for neural models; LightGBM and TF-IDF
models run on CPU.

### 2. Pipeline (per dataset; see `code/PIPELINE.md`)

```bash
export ECR_DATA_ROOT=/path/to/raw   ECR_OUT=/path/to/run_root
ecr audit                                   # schema/label audit, input manifest
ecr plan                                    # freezes analysis/context/explanation plans and run_matrix.csv
ecr prepare   --dataset DS --split S0       # 70/15/15 stratified split (S1, S2 = additional splits)
ecr retention --dataset DS --split S0       # restricted-context masks
ecr train     --dataset DS --split S0 --model M --seed K [--tune]   # every row of run_matrix.csv
ecr select    --dataset DS --split S0 --seed K                      # validation-only selection
ecr evaluate  --dataset DS --split S0 --seed K
ecr resample  --dataset DS --split S0                               # clustered bootstrap
ecr report                                  # writes report/*.csv (as in report_v13/)
```

`run_matrix.csv` lists all 741 registered runs (247 per dataset). Compare the plan files of a new run against
`plan_snapshots/` with the hash table above.

### 3. Tables and figures from the shipped results (CPU, stdlib only, seconds)

```bash
cd analysis
python3 scripts/make_tables.py          # -> tables/*.tex (incl. eight-model tab_budget.tex), figdata/*.dat, numbers.json
python3 compute_revision_numbers.py     # -> revision_numbers.json (asserts reproduction of existing values)
```

Both scripts regenerate the shipped `figdata/*.dat`, `numbers.json`, and `revision_numbers.json` byte for byte.
The revision command regenerates the eight-model budget table, including B3, and its three precision-curve inputs from the shipped per-seed aggregates.
To rebuild `analysis/data/` from a complete run root:
`ECR_RUN_ROOT=<run_root> python3 scripts/collect_metrics.py data`.

### 4. Tests

```bash
cd code && git init -q && git add -A && git commit -qm snapshot   # several tests record the source commit
python -m pytest -q
```

On a CPU-only machine: 168 passed, 5 failed. The five failures are subprocess lane tests
(`test_L1_lane_epoch_backup_is_separate_from_score_backup`, `test_L7_attempt_sync_before_real_child`,
`test_L1_R1_sigkill_preserves_binding_and_allows_approved_resume`,
`test_started_child_survives_parent_crash_as_blocked_attempt`,
`test_cpu_lane_child_and_backup_work_without_nvidia_smi`) and fail identically on the unmodified `9e88d4b6` tree
in the same environment. `ecr audit --samples` expects a data-sample file that is omitted with the raw data.

## Anonymization

For double-blind review, host names, user names, absolute paths, and author names were replaced with neutral
placeholders (`gpu-host-1`, `gpu-host-2`, `data-host`, `$ECR_HOME`, `$USER_DATA`, `operator`, `<prior-paper-pdf>`,
`first author`). In `code/src/ecr/config.py`, the absolute path of the prior code tree became
`PRIOR_V13_TREE = os.environ.get("ECR_PRIOR_V13_TREE", "<prior-v1.3-tree>")`; this path is consulted only when
reusing score files from the `5921a1b4` working tree. Numeric fields, hashes, and identifiers are unchanged.

## License

MIT (see `LICENSE`).
