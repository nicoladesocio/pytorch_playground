# HANDOFF_007 - P2-15 and P2-26/P3-13 measured work

**Agent:** seventh agent (session 7)
**Date:** 2026-11-30
**Host:** `LX0350043`, native Ubuntu 22.04.5
**GPU:** NVIDIA RTX A1000 6GB Laptop GPU - Ampere `sm_86`
**Cards:** `P2-15` DONE on PR 7 · `P2-26` DONE · `P3-13` DONE · `P1-3` restored to TODO
**Branches:** `agent/sgd-clip-verdict-and-val-pool` (P2-15) · `agent/resolve-final-config` (P2-26/P3-13)

## P2-15

The corrected augmentation A/B passed 24/24 canonical-cache cells across seeds 42–44.
Evidence: [E041](../evidences/E041-augmentation-ab-at-227-px-canonical-caches.md).
Pull request: https://github.com/nicoladesocio/pytorch_playground/pull/7

## P2-26/P3-13 resolution

P2-26 required a measured lr/batch pairing or a reduction to already-measured sizes.
The final CONFIGs now use:

| Network | lr | train batch | eval batch | Evidence |
|---|---:|---:|---:|---|
| AlexNet | `3e-4` | 32 | 64 | E031 |
| GoogLeNet | `1e-4` | 64 | 128 | E030 |

Changed:

- `AlexNet/train_final.py`: batch 96 -> 32, eval batch 128 -> 64.
- `GoogLeNet/train_final.py`: batch 128 -> 64, eval batch 192 -> 128.

Both scripts completed GPU smoke with 16-mixed:

```text
AlexNet: cuda:0, val_acc=16.6667, 2 epochs
GoogLeNet: cuda:0, val_acc=8.3333, 2 epochs
```

Evidence: [E042](../evidences/E042-final-config-batch-pairings-and-smoke.md).

## Environment

```text
PASS=7  FAIL=0  WARN=0
VERDICT: GPU_OK
```

## Open

P1-3 remains TODO. Full final convergence and a reproducible end-to-end final-run checkpoint remain
human-run work on the target hardware.

## PR

- **Branch:** `agent/resolve-final-config`
- **Pull request:** https://github.com/nicoladesocio/pytorch_playground/pull/8
- **Status:** Open; not merged.
