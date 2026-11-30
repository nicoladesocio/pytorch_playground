# HANDOFF_009 - P2-26/P3-13 batch-pairing resolution

**Agent:** eighth agent (session 8)
**Date:** 2026-11-30
**Host:** `LX0350043`, native Ubuntu 22.04.5
**GPU:** NVIDIA RTX A1000 6GB Laptop GPU - Ampere `sm_86`
**Cards:** `P2-26` DONE · `P3-13` DONE · `P1-3` restored to TODO
**Branch:** `agent/resolve-final-config`

## Why this session changed direction

The user directed that all existing IN PROGRESS cards be completed before a new card is started.
P3-13 was already in progress, so P1-3 work was paused and restored to TODO without being committed.

## P2-26 resolution

P2-26 allows the final CONFIG to be reduced to measured batch sizes instead of extrapolating to
a larger GPU. The measured pairings are:

| Network | lr | train batch | eval batch | Evidence |
|---|---:|---:|---:|---|
| AlexNet | `3e-4` | 32 | 64 | E031 |
| GoogLeNet | `1e-4` | 64 | 128 | E030 |

Changed:

- `AlexNet/train_final.py`: batch 96 -> 32, eval batch 128 -> 64.
- `GoogLeNet/train_final.py`: batch 128 -> 64, eval batch 192 -> 128.

## Verification

Hardware verdict:

```text
PASS=7  FAIL=0  WARN=0
VERDICT: GPU_OK
```

Both final scripts completed GPU smoke:

```text
AlexNet: 16-mixed, cuda:0, val_acc=16.6667, 2 epochs
GoogLeNet: 16-mixed, cuda:0, val_acc=8.3333, 2 epochs
```

Evidence: [E042](../evidences/E042-final-config-batch-pairings-and-smoke.md).

## Open

P1-3 remains TODO. Full final convergence and a reproducible end-to-end final-run checkpoint remain
human-run work on the target hardware.

## PR

- **Branch:** `agent/resolve-final-config`
- **Pull request:** https://github.com/nicoladesocio/pytorch_playground/pull/8
- **Commit:** `0dc10b6`
- **Status:** Open; not merged.
