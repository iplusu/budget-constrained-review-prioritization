<!-- Public copy of the frozen A4 amendment. Host names, absolute paths, and internal approval-channel and
     task identifiers on lines 3, 5, 109, 121, and 127 are redacted; all design, data, and decision text is verbatim.
     Frozen original sha256: 4e646014274060a06d923f69ae3431a00536ad268f3c7633bed26e74f0d7704d. -->

# ECR v1.3 — A4: YelpCHI Y/N label-subset sensitivity analysis

Status: **FROZEN 2026-11-28 EST (author approval of decisions D1–D5, all option A). Frozen before any Y/N audit, fit, or score.** Draft sha256 797de24b9e3a019e5a501b6b39b70f43e72d7c154ad5cc370507712f7ad373f0.

Draft prepared 2026-11-28.
Evidence: `yn_sensitivity/evidence/` (`yn_counts.py/.json`, `yn_compute_estimate.py/.json`, `v13_baseline.py`). Label provenance: `../yelpchi_provenance.md`.

## 1. Purpose

v1.3 codes YelpCHI `label = 1` for Y and `label = 0` for N, NR, and YR. YR reviews come from reviewer-profile crawls and were *assumed* filtered by the crawler (README), so the v1.3 negative class contains 266,764 (Hotel) and 318,678 (Restaurant) reviews that the source treats as probably filtered. A4 tests whether the paper's conclusions hold when supervision and evaluation use only the business-page labels Y and N, the set Mukherjee et al. (ICWSM 2013) used.

A4 is a post hoc sensitivity analysis whose full design is fixed in this document before any Y/N model is trained or scored. It adds results; it changes no v1.3 result, rule, or claim.

## 2. Data (exact counts, verified 2026-11-28 by `evidence/yn_counts.py`)

Join: CSV `review_id` = `yelpchi_<hotel|restaurant>_` + DB `review.reviewID`. Every CSV row matches exactly one DB row (0 unmatched, 0 duplicate review_ids). The DB rows missing from the CSVs are the empty-text reviews (Hotel 1, Restaurant 2, all Y), so the CSVs carry Y = 779 / 8,301.

| | Hotel | Restaurant |
|---|---|---|
| v1.3 CSV rows (sha256 prefix) | 688,328 (14b752f7) | 788,469 (02d9ca69) |
| flagged × label: Y→1 / N→0 | 779 / 5,078 | 8,301 / 58,716 |
| flagged × label: YR→0 / NR→0 | 266,764 / 415,707 | 318,678 / 402,774 |
| **Y/N labeled rows** | **5,857** | **67,017** |
| Y/N prevalence (v1.3 prevalence) | 13.30% (0.113%) | 12.39% (1.053%) |
| S0 train / validation / test (pos) | 4,099 (545) / 877 (116) / **881 (118)** | 46,911 (5,810) / 10,052 (1,245) / **10,054 (1,246)** |
| v1.3 S0 test n_eval | 103,251 | 118,272 |

(The card's estimate "test ≈ 879, positives ≈ 117" is superseded by the exact 881 / 118 above, from the v1.3 floor rule.)

## 3. Two pre-specified variants

Both variants use the same Y/N labeled cohort, so train/validation/test membership is identical between them. They differ only in what happens to YR/NR rows.

**V-ctx — label-only change (primary).** All rows are kept. Y→1, N→0, and YR/NR rows carry their source flag (`"YR"`, `"NR"`) in the `label` column. The unchanged v1.3 code maps any label outside {0, 1} to `unlabeled` (`labels.build_registry`, L33/L48), so these rows become `split = context`, `evaluation_eligible = False`, and stay as graph and neighbour-summary context nodes (`split.make_split`, L82). The graph, A/P inputs, and review-node population equal v1.3's; only the supervised and evaluated labels change. This isolates the question in §1.
Dataset IDs: `yelpchi_hotel_ynctx`, `yelpchi_restaurant_ynctx`.

**V-drop — Y/N-only dataset (secondary).** Only Y/N rows are kept (the Mukherjee et al. dataset). Graph context shrinks sharply:

| V-drop graph | Hotel | Restaurant |
|---|---|---|
| review nodes | 5,857 | 67,017 |
| authors (share with one review) | 5,027 (89.5%) | 35,027 (68.5%) |
| businesses (median reviews per business) | 72 (60) | 129 (492) |

Dataset IDs: `yelpchi_hotel_yn`, `yelpchi_restaurant_yn`.

In V-ctx, 94.3% (Hotel) and 63.5% (Restaurant) of Y/N authors have at least one more review in context.

## 4. Fixed design (identical to v1.3 unless stated)

- **Code**: tree `9e88d4b6` (v13_hgtfix_20261030, the restaurant canonical tree). The only edit is `src/ecr/config.py`: `DATASET_IDS` becomes the four IDs in §3, and `SOURCES` gets four entries (path, sha256, rows, `user_col = "user_id"`). One commit. No other source file changes. `PROTOCOL_VERSION` stays `v1.3`.
- **Inputs**: four derived CSVs, built from the sha-verified v1.3 CSVs and a `review_id → flagged` key file exported from the two SQLite DBs. Builder script, key-file sha256, and output sha256 and row counts are recorded in A4. The CSVs stay on the execution host and never enter the public repository (README: no redistribution). The repository receives the builder script and checksums only.
- **Split S0**: regenerated in each Y/N dataset with the v1.3 rule. Within each class, order by SHA256(dataset_id | S0 | 20261001 | review_id) and cut at floor(0.70n) / floor(0.15n); the remainder is test (`split.make_split`, unchanged). Because `dataset_id` enters the hash, S0 membership is new and not a restriction of v1.3 S0. S1/S2 are not run (`--seeds-map "S1= S2="`).
- **Run matrix**: the full v1.3 S0 matrix for each dataset, 175 fits = main 55 + stage7 representation 20 + stage8 pathway 20 + stage12A controlled retention 80, plus 9 tuning cells at seed 42. The full S0 matrix is required because `cli.analysis_inputs` fails closed unless every registered S0 run is scored. The S0 main contrasts are the A4 primary outputs; stages 7, 8, and 12A are produced and reported as secondary.
- **Seeds**: 42–46; tuning seed 42; ≤12 registered settings per family, frozen at seed 42 before the five-seed runs (CONFIRM_1).
- **Models and settings**: B0–B6, G1, G2, D0 with the v1.3 search spaces, training rules (fp16 autocast, checkpoint = max validation AP, class weight n_neg/n_pos on train labels), and capacity matching.
- **B2 encoder**: **retrained** for every seed on Y/N train labels with the single registered recipe (lr 2e-5, 3 epochs, batch 16, grad-clip 1.0). The T cache (frozen B2 embedding, all review nodes) is regenerated per seed, and every T-dependent model (D0, B4a, B4b, B5, B6, G1, G2) consumes the new T. A v1.3 B2/T would carry YR/NR-as-negative supervision into the features and confound the test. Base weights: the v1.3 DeBERTa-v3-base cache, copied from `production_v13_hotel_20261023/hf_cache_c_queue` and loaded with `HF_HUB_OFFLINE=1`; the snapshot commit is recorded.
- **Resource rules**: A1/A2/A2-3 apply unchanged (G2 cap 52 GiB with 80 GiB fallback; other models 32 GiB). A3-type non-finite failures are reported as failures (L174).
- **Evaluation**: AP; budgets 0.1/0.5/1/2/5/10/20% with k = ⌈b·n_eval⌉ (L221); headline budgets 0.1–2%; crossed, user, and business cluster bootstrap with 2,000 replicates and base seed 20261004; contrasts and evidence classes (`favors_first` / `favors_comparator` / `uncertain` / support-limited, L307) computed by the unchanged `select / evaluate / resample / report` commands.

## 5. Small test populations (pre-specified handling)

k per budget (test / validation):

| budget | 0.1% | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|---|
| Hotel Y/N (test 881, 118 pos) | 1 / 1 | 5 / 5 | 9 / 9 | 18 / 18 | 45 / 44 | 89 / 88 | 177 / 176 |
| Restaurant Y/N (test 10,054, 1,246 pos) | 11 / 11 | 51 / 51 | 101 / 101 | 202 / 202 | 503 / 503 | 1,006 / 1,006 | 2,011 / 2,011 |

- The existing L239 rule applies unchanged: k < 50 is flagged `coarse_queue`, estimates and intervals stay visible, and fine-grained superiority claims are restricted. For Hotel Y/N, every headline budget (k = 1, 5, 9, 18) and the 5% budget (k = 45) is coarse. Hotel conclusions therefore rest on AP and the 10% and 20% budgets (k = 89, 177). For Restaurant Y/N, only 0.1% (k = 11) is coarse.
- At k = 1, precision is 0 or 1 per seed. These cells are reported with their flag and are read as support-limited.
- The budget grid, the headline set, and the k rule stay as registered. A4 adds no budgets and merges none.
- Y/N prevalence (≈13%) is about 100× (Hotel) and 12× (Restaurant) the v1.3 prevalence, so AP levels and precision ceilings sit on a different scale. A4 compares **evidence classes and directions**, never raw AP levels across label sets.
- In V-drop Hotel, crossed bootstrap clusters on at most 72 businesses. Interval widths are reported as computed.

## 6. Pre-specified outputs and comparison

All four datasets are reported in full, whatever the results show: every fit, failure, budget, contrast, and support flag. Scope, variants, and rules stay as written here. Any analysis added after Y/N results are seen is labelled exploratory.

**Table YN-1 — support.** Per dataset: rows, positives, negatives, train/validation/test counts, prevalence, k per budget, coarse flags (§2, §5), plus the V-drop graph statistics (§3).

**Table YN-2 — claim-level comparison** (S0, full_context; per dataset and variant, next to v1.3 S0 for the same YelpCHI dataset). Cell counts come from `report/graph_value_assessment.csv` (8 cells per contrast = AP + 7 budgets):

| claim | quantity | v1.3 S0 Hotel | v1.3 S0 Restaurant |
|---|---|---|---|
| C1 graph never beats B6 | GRAPH_G1_B6 + GRAPH_G2_B6 `favors_first` | 0 / 16 | 0 / 16 |
| C2 B6 ahead of graph | same contrasts, `favors_comparator` / `uncertain` | 10 / 6 | 15 / 1 |
| C3 no graph-policy premium | GRAPH_POLICY_PREMIUM `favors_first` (`favors_comparator` / `uncertain`) | 0 / 8 (3 / 5) | 0 / 8 (7 / 1) |
| C4 graph vs MLP summaries | GRAPH_G1_B5 + GRAPH_G2_B5 `favors_first` / `favors_comparator` / `uncertain` | 5 / 0 / 11 | 0 / 15 / 1 |

(v1.3 values recomputed with `evidence/v13_baseline.py` from `report_v13/graph_value_assessment.csv`. Across all splits and datasets: graph vs B6 0/144, graph-policy premium 0/72, graph vs B5 30/144.)

**Pre-specified reading.**
- C1 or C3 is *changed* in a dataset and variant when at least one Y/N cell of that claim is `favors_first`. AP and non-coarse budget cells carry the claim. Coarse cells are listed with their flag.
- C1 or C3 is *held* when the Y/N `favors_first` count is 0.
- C2 and C4 are reported as the count shift from v1.3 to Y/N (directional description, no threshold).
- `uncertain` cells read as uncertain in both directions.

**Table YN-3 — cell-level agreement.** For each contrast × metric cell: v1.3 evidence class, Y/N evidence class, mean difference with crossed interval, k, and coarse flag. The 3×3 agreement counts are reported per dataset and variant.

**Table YN-4 — B2 diagnostics.** Per seed: validation AP, best epoch, and validation prevalence (Hotel 116/877, Restaurant 1,245/10,052). Seeds with validation AP ≤ 1.5 × prevalence are flagged `near_baseline`. They are reported and kept, as in v1.3. In v1.3, B2 validation AP was 0.0011–0.0013 in 4 of 5 Hotel seeds (prevalence 0.0011) and 0.0105–0.0146 in 3 of 5 Restaurant seeds (prevalence 0.0105).

**Secondary outputs.** Stage 7, 8, and 12A contrasts (including CTX_FULL_NONE, CTX_PARTIAL_NONE, CTX_FULL_PARTIAL) are reported descriptively next to v1.3 S0. Compute costs come from the new `compute_costs.csv`.

**Manuscript use.** One robustness paragraph and one supplementary table built from YN-2 and YN-3, written after results exist and passed through the usual review round. Wording follows the pre-specified reading above.

## 7. Outputs (paths)

The Y/N scope holds `plan/`, `<dataset_id>/{audit,S0}/`, `report/`, and the queue logs. The comparison script `compare_yn.py` (Tables YN-1 to YN-4) is written and frozen with A4 before launch. It reads only `report/*.csv` from the Y/N scope and `report_v13/*.csv`. Results are copied to `yn_sensitivity/results/`.

## 8. Unchanged

v1.3 scopes, results, code trees, manuscript, Prism, and the public repository stay as they are. A4 runs in a new scope with new dataset IDs.

## 9. Decisions (user, 2026-11-28 — all option A)

- **D1 variants = A**: V-ctx (primary) and V-drop (secondary), both as specified in §3.
- **D2 stage scope = A**: full S0 matrix per dataset (175 fits + 9 tuning cells), unmodified code path (§4).
- **D3 B2 = A**: B2 retrained per seed on Y/N train labels; T regenerated per seed; all T consumers use the new T (§4).
- **D4 disk = A**: V-ctx datasets run sequentially (Hotel, then Restaurant). After a dataset's S0 analysis (select/evaluate ×5 seeds + resample) completes, its checkpoint generation directories are released; scores, manifests, registries (checkpoint sha256 included) stay. `yelpchi_restaurant_ynctx` starts only when /data free ≥ 200 G.
- **D5 host/lanes = A**: one GPU host, two lanes in one scope (`--tag`): lane `drop` = `yelpchi_hotel_yn` → `yelpchi_restaurant_yn`; lane `ctx` = `yelpchi_hotel_ynctx` → (release + 200 G gate) → `yelpchi_restaurant_ynctx`.

## 10. Freeze notes (operational, fixed before any Y/N result)

- `compare_yn.py` (Tables YN-1–YN-4) is frozen with A4, sha256 `a62beaa3a0d42223a3344dd1b94ccae35e87dfa4f32af05b57ec44f480984e0d`. Self-test against `report_v13` reproduces the §6 v1.3 column. YN-2/YN-3 read only `report/graph_value_assessment.csv`; YN-1 support counts and YN-4 B2 diagnostics are not in the report CSVs, so they read `<ds>/S0/cohort_manifest.json` and `<ds>/S0/run_registry.csv` of the Y/N scope.
- Retry rules = A1–A3 unchanged. The G2 OOM / FileExistsError auto-approval (A2 automation) is applied to the Y/N scope with the same narrow criteria; non-finite failures are reported (L174); any other retry needs user approval.
- Launch: user-level `systemd-run --user` units (`ecr-yn-drop`, `ecr-yn-ctx`) under the operator's own uid, `Restart=on-failure`; root is never used.
- The final `ecr report` for the Y/N scope is run once after both lanes finish.
