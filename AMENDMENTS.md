# ECR v1.3 — protocol amendments (documented revisions, protocol_v1_1.txt L342)

## A1 — G2 per-process VRAM cap 32 GiB → 40 GiB (2026-11-20, before any affected outcome)

- **Clause**: L342 "A resource problem requires a documented revision before outcomes, not post hoc dropping of difficult datasets or masks."
- **Problem**: G2 (HGT) tuning/fit exceeds the 32 GiB per-process allocator cap (`ecr/lane.py` GPU_BOOT, audit §6, set in v1.2) on yelpchi_restaurant and some yelpchi_hotel splits. Evidence (fp16, `expandable_segments:True` already on):
  - yelpchi_restaurant/S0 G2.tuning s42 (gpu-host-2, attempt 1775b025): OOM allocating 1.78 GiB at the 32 GiB cap with 60.47 GiB physically free.
  - yelpchi_hotel/S2 G2.tuning s42 (gpu-host-2, attempt 76eff631): OOM at 32.63 GiB in use.
  - yelpchi_hotel/S1 G2.tuning s42 (gpu-host-1, attempt dc7d9d1d): OOM at 32.16 GiB in use (28.62 allocated + 2.82 reserved).
  - The allocator fix (`expandable_segments`) alone did not resolve it → demand exceeds the cap, not fragmentation.
- **Change**: G2 only, cap 40 GiB; queue pre-start gate for G2 = 43 GiB free (same 3 GiB margin as 35/32). All other models keep 32 GiB.
- **Where**: `ecr_c_queue.py` (`G2_CAP_GIB`, `boot_for`) — the queue driver, outside the hashed `ecr` package. `ecr/lane.py` is untouched, so `score_dependencies` source hashes and every completed run's provenance are unchanged.
- **Unchanged**: model code, settings grid, frozen run_matrix, seeds, splits, labels, precision (fp16 autocast), checkpoint rule. The cap is an allocator limit; it decides only whether a fit fits in memory, not what it computes.
- **Mixed-cap disclosure**: G2 runs that already completed under 32 GiB (e.g. hotel S0/S1 on gpu-host-2, hotel S0/S2 and restaurant S0 tuning on gpu-host-1) are kept as-is. G2 runs launched under 40 GiB are identifiable by the `[cap] <run_id>: per-process cap 40GiB` line in `production_v13_*/c_queue_watchdog.log`.
- **Retries**: the failed G2 attempts above (and later G2 OOM attempts) are re-run under explicit approval (`ecr_approved_attempts.txt`). Prior-attempt checkpoints are moved to `<split>/quarantine_retry/`, not deleted.
- **Decision**: option A (of A cap / B report-as-failed / C shrink G2 settings), applied 2026-11-20.
- **Correction (11-23)**: "restaurant S0 tuning on gpu-host-1" in the mixed-cap line above is wrong — that cell never completed (OOM at 32 and at 40). No yelpchi_restaurant G2 run has completed under any cap so far.

## A2 — G2 per-process VRAM cap 40 GiB → 50 GiB, 80 GiB fallback (2026-11-23, before any affected outcome)

- **Clause**: L342, same as A1.
- **Problem**: A1's 40 GiB is still below G2's demand. Every G2.tuning attempt under 40 GiB failed at the same point, on both hosts:
  - yelpchi_restaurant S0/S1/S2: OOM at 39.59 GiB in use (38.74 allocated by PyTorch), 40 GiB allowed — 16 attempts across gpu-host-2+gpu-host-1.
  - yelpchi_hotel S2 (gpu-host-2) / S1 (gpu-host-1): OOM at 40.58 GiB in use (39.75 allocated) — 5 attempts.
  - Identical numbers across attempts and hosts → a deterministic demand above 40 GiB, not co-tenant pressure (≥54 GiB physically free at each failure).
  - Peak demand is unknown (OOM reports only the cap point), so the cap is set to the largest value that still fits one H100 (95,830 MiB total) with a co-tenant margin.
- **Change**: G2 only, cap 50 GiB (user decision 2026-11-23: try 50 GiB first instead of 80); G2 pre-start gate = 53 GiB free (cap+3, same margin rule). All other models stay at 32 GiB.
- **Where / unchanged**: as A1 (`ecr_c_queue.py` `G2_CAP_GIB`; hashed `ecr` package untouched; model code, settings grid, run_matrix, seeds, splits, labels, fp16, checkpoint rule unchanged).
- **Mixed-cap disclosure**: completed G2 runs keep the cap they ran under (32, 40, 50, or 80). Runs launched under A2 log `[cap] <run_id>: per-process cap <N>GiB`.
- **If 50 GiB also fails**: one fallback round at 80 GiB (original A2 setting, gate 83 GiB). If 80 GiB fails too: hardware ceiling for one H100 in this setup → report those G2 cells as failed (L174), no further cap change.
- **Automation (11-23)**: the queue picks the cap per cell (`g2_cap`): 80 GiB only when that cell's last attempt hit the 50 GiB cap, else 50 GiB. The watchdog runs `ecr_approve_g2_oom.py` every 5 min, which auto-approves G2 OOM retries except a cap hit at 80 GiB (that one stays blocked → L174). "Cap hit" = in-use within 1 GiB of the allowed cap; an OOM well below the cap is GPU contention (other jobs on the device) and is retried at 50 GiB, not counted as a cap failure.
- **Observed (11-23, before 50 GiB took effect)**: runs launched under 80 GiB completed G2.tuning for yelpchi_restaurant/S0 (gpu-host-1, 6eabf919), yelpchi_hotel/S2 (gpu-host-2, 8fbb0b92), yelpchi_hotel/S1 (gpu-host-1, 9b6e6121). yelpchi_restaurant/S0 on gpu-host-2 (b95970be) OOM'd at 42.59 GiB in use with 80 allowed — contention, not the cap; it shows restaurant G2.tuning needs more than ~45.6 GiB (42.59 + the failed 3.01 GiB allocation) at some setting. So 50 GiB may still be tight for restaurant; the 80 GiB fallback covers it.
- **Decision**: user delegated decision gates ("추천방식으로", 11-22); applied 2026-11-23; user revision 2026-11-23: 80 GiB -> 50 GiB first (80 GiB kept as fallback).

A2-2 (2026-11-24): G2_CAP_GIB 50 -> 49 (유저 지시 — 49G 게이트(52GiB)로 gpu-host-2 VLLM 공존 시도).

A2-3 (2026-11-24, A2-2 대체): G2_CAP_GIB 49 -> 52, G2 게이트 마진 3G -> 0 (게이트 = cap).
근거: 막힌 셀(S0 s42-46)은 50G 캡에서 50.39GiB 사용 실측 — 49G로는 캡터치 OOM->80G fallback->VLLM 대기로 순환.
52G = gpu-host-2 물리 여유(~52GiB, VLLM 34.9G 점유 중)에 맞춰 VLLM 공존 실행. 52G 캡터치 OOM 시 80G fallback 유지(80G 실패 = L174).
리스크: 게이트 마진 0 = 기동 직후 타 프로세스 증분 시 경합 OOM 가능 -> cap_hit 경합 판정 시 52G 재시도 (gpu-host-1 복제본이 91G 여유로 완주 커버).

## A3 — gpu-host-1 replica yelpchi_restaurant/S0: s46 failures closed, S0 analysis taken from gpu-host-2 (2026-11-25, before any affected outcome)
- main (yelpnyc + yelpchi_restaurant) runs as a full replica on both hosts (same matrix, no seeds-map). One host's complete analysis per split suffices.
- gpu-host-1 S0/s46: D0.main (attempt 01436ee9), B4a.main (6ae9ebe9) failed 6/6 attempts, B5.controlled_retention C0 (3de72c06) failed attempts 2–6 after a completed first run — all `FloatingPointError: non-finite loss/validation AP; no successful checkpoint`. Retries stop here; these are reported as failures (L174).
- Consequence: gpu-host-1 S0 select s46 and S0 resample cannot complete (fail-closed by design in `cli._load_scores` / resample seed-set check). The ecr package is left unchanged: any edit changes `score_dependencies()` hashes for every completed fit, and the fail-closed rule (L175) stays intact.
- yelpchi_restaurant/S0 analysis (select/evaluate/resample) for the paper comes from gpu-host-2, where the same s46 cells completed (D0, B4a, B5). Remaining on gpu-host-2 at this date: G2.main s44/s45 (G2 OOM path, A2), then S0 resample.
- Disclosure for the final report: gpu-host-1 replica S0/s46 D0·B4a·B5 non-finite failures; gpu-host-2 S0/s46 same cells completed — the non-finite outcome is host-specific for this replica.
