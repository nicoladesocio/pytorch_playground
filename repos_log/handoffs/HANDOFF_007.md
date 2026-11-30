# HANDOFF_007 - P2-15 resolved; P2-28/P2-29 cleanup committed next

**Agent:** seventh agent (session 7)
**Date:** 2026-11-30
**Host:** `LX0350043`, native Ubuntu 22.04.5, i7-13800H (20 cores), 62 GB RAM
**GPU:** NVIDIA RTX A1000 6GB Laptop GPU - Ampere `sm_86`, 6144 MiB, driver 535.309.01, CUDA 12.2
**Branch:** `agent/sgd-clip-verdict-and-val-pool`
**Cards:** `P2-15` **DONE**; `P2-28` and `P2-29` cleanup is pending commit; `P2-25` remains open
**Read next:** only this file plus the current `KANBAN.md` and `goal.md`

## TL;DR

1. **P2-15 is resolved for fixed-batch memorisation.** The corrected `check_learn.py --arm both`
   A/B passed 24/24 scoped cells on the GPU: 2 models x 2 arms x 2 canonical caches x 3 seeds.
   Evidence: [E041](../evidences/E041-augmentation-ab-at-227-px-canonical-caches.md).
2. The earlier close [E029](../evidences/E029-augmentation-ab-both-arms-identical-images.md) remains
   superseded because its arms saw different batches and the batch was unseeded.
3. The worktree inherited uncommitted cleanup changes for P2-28/P2-29 and E040. Those changes are
   preserved and included with this close; the branch remains the predecessor's feature branch.

## Environment

Host-only probe:

```text
VERDICT: HOST_ONLY
```

Inside `ppg-dev`:

```text
PASS=7  FAIL=0  WARN=0
VERDICT: GPU_OK
         CUDA forward+backward verified on both networks
```

## P2-15 command

```bash
docker exec ppg-dev bash -lc 'cd /workspace && for seed in 42 43 44; do
  echo "=== seed=$seed ==="
  python probes/check_learn.py --device cuda --cache 51200t --arm both --lr 1e-3 \
    --image-size 227 --steps 200 --batch 32 --classes 10 --seed $seed || exit $?
done'
```

The run passed seed 42, seed 43, and seed 44. Key seed-42 results:

```text
AlexNet  cuda eval  3.1352 -> 0.1214  acc 0.969  PASS
GoogLeNet cuda eval 3.6925 -> 0.0154  acc 1.000  PASS
AlexNet  cuda train 3.1352 -> 0.2577  acc 0.906  PASS
GoogLeNet cuda train 3.6928 -> 0.4901  acc 0.906  PASS
```

Seed 43 and seed 44 each passed all eight cells across both caches.

## What this does not show

- It does not prove held-out convergence or replace E030/E031.
- It does not test CPU or the sparse 1024-sample cache.
- It is a fixed-batch memorisation result: augmentation did not block the networks from learning
  the same pinned batch on this 227 px A/B.

## Files changed

- Added `repos_log/evidences/E041-augmentation-ab-at-227-px-canonical-caches.md`
- Added E041 to `repos_log/evidences/INDEX.md`
- Moved `P2-15` from TODO to DONE in `repos_log/KANBAN.md`
- Preserved and includes the predecessor's uncommitted P2-28/P2-29 cleanup:
  `probes/check_learn.py`, evidence and index updates, and corresponding repository documentation

## Open work

- `P2-25` remains open. It has eliminated optimiser-side candidates and still needs a defensible
  data/feature-extractor experiment. Do not add another optimiser regulariser variant.
- `P2-26` remains open for measured final-script throughput.
- P1/P2/P3 TODO cards remain available in the live board.

## Cleanup

- The container started for this run must be removed before the PR is considered complete.
- `git status` and any generated files must be checked before commit.

## PR

- **Branch:** `agent/sgd-clip-verdict-and-val-pool`
- **Pull request:** https://github.com/nicoladesocio/pytorch_playground/pull/7
- **Commit:** `eeb4c73` plus the handoff PR-link follow-up
- **Status:** Open; not merged.
