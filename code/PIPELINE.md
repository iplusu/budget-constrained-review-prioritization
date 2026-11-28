# ECR Review-Prioritization Protocol v1.1 — Pipeline

Implementation of the Phase 2 core pipeline for the pre-registered protocol
(`protocol/protocol_v1_1.txt`). Every registered rule cites its protocol line in the source.
Phase 1 audit evidence: `phase1/`. Confirmed decisions: `phase1/decision_log.csv`.

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e .            # CPU deps: numpy/pandas/scipy/sklearn/lightgbm
pip install -e ".[gpu]"     # + torch 2.7.0, torch_geometric 2.6.1, transformers 4.46.3 (GPU host only)
pip install -e ".[test]"
```

Package is `ecr` (src layout). Entry point: `ecr` (also `python -m ecr`).
All artifacts go under `--out DIR` (default `outputs/`), organized as
`<out>/plan`, `<out>/<dataset>/<split>/...` (Appendix C contracts, `src/ecr/reporting.py`).

## Entry points (Appendix B L464 — each stage fails on stale dependencies)

| Command | Purpose | Needs GPU? |
|---|---|---|
| `ecr --out OUT audit --dataset DS --raw PATH` | Stage 1: schema/label audit, P/N/U, manifest | no |
| `ecr --out OUT plan` | Freeze `analysis_plan.json`, `explanation_plan.json`, `context_plan.json`, `run_matrix.csv` (SHA256-locked) | no |
| `ecr --out OUT prepare --dataset DS --split main` | Stage 3: 70/15/15 stratified split (+2 additional), membership lists | no |
| `ecr --out OUT retention --dataset DS --split main` | Stage 12A: C0/CP(0.25)/CFULL masks, seeds 260101-3, retained incidences, nesting checks | no |
| `ecr --out OUT train --model B2 ...` | Model fit per run_id (seeds 42-46). See GPU list below | mostly |
| `ecr --out OUT select ...` | Aliases B4/N/G, fusion alpha, policies — validation only | no |
| `ecr --out OUT evaluate ...` | AP/ROC/budget queues from saved scores (exact k, SHA256 tie-break) | no |
| `ecr --out OUT resample ...` | Stage 11: user/business/crossed reweighting, 2000+200 replicates | no |
| `ecr --out OUT report ...` | Appendix C artifact generation | no |

## Tests (CPU-only, synthetic fixtures with known answers — Appendix B)

```bash
.venv/bin/python -m pytest          # 70 passed, 1 skipped
```

Covers: metric fixtures (AP noninterpolated, undefined-class), exact-k queues +
reproducible ties, leave-one-out moments (0/1/many neighbors, missing ratings),
split masks, retention nesting/label-blindness, fusion alpha endpoints, B5/B6 input equality,
graph zero-edge readout.

## What still requires GPU (run on the H100 host, under the 45 GB free-VRAM gate)

1. `ecr --out OUT train --model B2 --dataset yelpnyc --split main --seed 42` — DeBERTa-v3
   fine-tune (slow tokenizer, pre-tokenize + `pad_sequence`, FP16, batch 16, max_length 256,
   class-weight from train-only labels, val-AP checkpoint). Proven recipe: `phase1/reference_smoke.py`.
2. `train` for D0/B4a/B5/G1/G2 (torch / torch_geometric) — T cache reuse from the frozen B2 encoder.
3. B3/B4b/B6 (LightGBM) run CPU-only but consume the T cache produced in step 1.
4. Stage 12A restricted-context refits (B5/B6/G1/G2 × C0/CP × seeds × masks).

The NYC smoke test (Stage 6 line 168, train+val only) already exercises the B2→T→B3→B4a path.

## Hard rules

- Raw data read-only; labels never enter features; unknown labels never become negatives.
- Full-context scores reused in Stage 12A only on exact dependency-hash match.
- No test labels in training/selection; validation selects, test evaluates once.
- Failed runs are recorded, never dropped from the seed average.
