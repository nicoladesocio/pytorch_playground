# E040 — `check_learn.py` at `lr=1e-3`: 36/36 cells across seeds 42/43/44, worst cell at half the threshold

| | |
|---|---|
| **Status** | CONFIRMED — resolves `P2-28`. The probe's default `--lr` is now `1e-3`; the full 36-cell matrix passes, and the worst cell finishes at **0.6666 against a 1.3816 threshold** (2.07× margin). |
| **Cards** | `P2-28` (resolves it), `P2-21` (re-established on a stable default), `P2-29` (completes it) |
| **Command** | see §Commands — three copy-pasteable runs, one per seed |
| **Host** | `LX0350043`, RTX A1000 6GB Laptop GPU (sm_86), driver 535.309.01, torch 2.10.0+cu128, container `ppg-dev6` from `ppg-gpu:latest` |
| **First recorded** | cleanup pass after [HANDOFF_006](../handoffs/HANDOFF_006.md) |

## Why this experiment exists

[E039](./E039-e023-learning-matrix-not-reproducible-across-seeds.md) showed that at the probe's
then-default `lr=3e-3` only **34/36** cells pass, and the two failures move between caches *and*
devices as the seed changes. [E032](./E032-check-learn-probe-bugs-and-lr-sensitivity.md) had
already shown the cause is the probe's own hyperparameter, not the networks: on one fixed
batch/seed/images at 227 px, `1e-3` → 16/16 PASS, `3e-3` → 4/8, `1e-2` → 2/16.

`P2-28`'s acceptance is to pick an `lr` whose baseline sits comfortably above the pass threshold on
**both** nets, make it the default with a comment naming the evidence, and document the
`--image_size`↔constructor coupling. `check_learn.py` now defaults to `1e-3` and carries that
comment. This file is the measurement that justifies the change — without it, the default move was
an assertion.

A cell PASSES when final loss < `0.6 ×` that network's own chance level
(`1.6·ln(K)`, `P2-17`): threshold **1.3816** for AlexNet (`chance 2.3026`) and **2.2105** for
GoogLeNet (`chance 3.6841`) at `K = 10`.

## Commands

Run **serially**, one seed at a time — see §Caveats. `--lr 1e-3` is written out explicitly even
though it is now the default, so this stays a recipe if the default moves again. Everything else is
the probe's default: `steps=200`, `batch=32`, `classes=10`, `image_size=160`, `arm=eval`.
~11 min per seed.

```bash
docker exec ppg-dev6 bash -lc 'cd /workspace && python -u probes/check_learn.py \
  --device both --steps 200 --lr 1e-3 --seed 42'

docker exec ppg-dev6 bash -lc 'cd /workspace && python -u probes/check_learn.py \
  --device both --steps 200 --lr 1e-3 --seed 43'

docker exec ppg-dev6 bash -lc 'cd /workspace && python -u probes/check_learn.py \
  --device both --steps 200 --lr 1e-3 --seed 44'
```

## Result

| Seed | Cells | Notes |
|---|---|---|
| 42 | **12/12** | includes the two cells that failed in E039 (`AlexNet/cpu/16384v`, `AlexNet/cuda/1024t_256v`) |
| 43 | **12/12** | |
| 44 | **12/12** | |
| **Total** | **36/36** | GoogLeNet 18/18, AlexNet 18/18 |

Worst cell in the whole matrix: `AlexNet/cpu/51200t_2048v` at seed 42, final loss **0.6666** against
the 1.3816 threshold. Second worst: `GoogLeNet/cpu/51200t_2048v` at seed 44, **0.6680** against
2.2105. No cell is within 2× of its threshold, which is what "comfortably above" means for
`P2-28`.

## Output

Verbatim, three runs.

```
===== SEED 42 =====
torch 2.10.0+cu128   cuda available: True   gpu: NVIDIA RTX A1000 6GB Laptop GPU
devices: ['cpu', 'cuda']
caches:  ['ILSVRC__imagenet-1k_51200t_16384v_auto_cf2d39fe2ecf', 'ILSVRC__imagenet-1k_51200t_2048v_auto_c58e22ff2538', 'ILSVRC__imagenet-1k_1024t_256v_auto_bdedb67a1a9e']
Selected 10 classes; per-class cached counts: min=68, median=69, max=73

=== ILSVRC__imagenet-1k_51200t_16384v_auto_cf2d39fe2ecf  arm=eval  (32 images, 10 classes, (160, 160), seed=42) ===
  AlexNet    cpu   eval   chance 2.3026   2.4999 -> 0.0145   med 0.0001 max 0.174   acc 1.000    72.2s   PASS
  AlexNet    cuda  eval   chance 2.3026   2.4424 -> 0.0039   med 0.0000 max 0.074   acc 1.000    10.2s   PASS
  GoogLeNet  cpu   eval   chance 3.6841   3.6925 -> 0.0019   med 0.0000 max 0.016   acc 1.000   172.5s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6949 -> 0.0425   med -0.0000 max 0.569   acc 1.000    13.9s   PASS
Selected 10 classes; per-class cached counts: min=67, median=68, max=73

=== ILSVRC__imagenet-1k_51200t_2048v_auto_c58e22ff2538  arm=eval  (32 images, 10 classes, (160, 160), seed=42) ===
  AlexNet    cpu   eval   chance 2.3026   2.5571 -> 0.6666   med 0.0000 max 12.226   acc 0.906    72.6s   PASS
  AlexNet    cuda  eval   chance 2.3026   2.4813 -> 0.1908   med 0.0000 max 3.283   acc 0.938     9.6s   PASS
  GoogLeNet  cpu   eval   chance 3.6841   3.6872 -> 0.0605   med 0.0000 max 0.300   acc 1.000   153.1s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6867 -> 0.0381   med 0.0000 max 0.026   acc 1.000    13.8s   PASS
Selected 10 classes; per-class cached counts: min=3, median=4, max=5

=== ILSVRC__imagenet-1k_1024t_256v_auto_bdedb67a1a9e  arm=eval  (32 images, 10 classes, (160, 160), seed=42) ===
  AlexNet    cpu   eval   chance 2.3026   2.5732 -> 0.0020   med -0.0000 max 0.047   acc 1.000    88.9s   PASS
  AlexNet    cuda  eval   chance 2.3026   2.4351 -> 0.0237   med -0.0000 max 0.499   acc 1.000     9.6s   PASS
  GoogLeNet  cpu   eval   chance 3.6841   3.6872 -> 0.0079   med -0.0000 max 0.000   acc 1.000   156.1s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6883 -> 0.0451   med -0.0000 max 0.013   acc 1.000    13.8s   PASS

OVERALL: all 12 cells learned -- both networks learn from real images on every device and arm tested, on every cached subset.
```

```
===== SEED 43 =====
torch 2.10.0+cu128   cuda available: True   gpu: NVIDIA RTX A1000 6GB Laptop GPU
devices: ['cpu', 'cuda']
caches:  ['ILSVRC__imagenet-1k_51200t_16384v_auto_cf2d39fe2ecf', 'ILSVRC__imagenet-1k_51200t_2048v_auto_c58e22ff2538', 'ILSVRC__imagenet-1k_1024t_256v_auto_bdedb67a1a9e']
Selected 10 classes; per-class cached counts: min=68, median=69, max=73

=== ILSVRC__imagenet-1k_51200t_16384v_auto_cf2d39fe2ecf  arm=eval  (32 images, 10 classes, (160, 160), seed=43) ===
  AlexNet    cpu   eval   chance 2.3026   2.7721 -> 0.0335   med 0.0000 max 0.860   acc 0.969    78.2s   PASS
  AlexNet    cuda  eval   chance 2.3026   2.7991 -> 0.1159   med 0.0000 max 1.779   acc 0.938     9.9s   PASS
  GoogLeNet  cpu   eval   chance 3.6841   3.6895 -> 0.0454   med 0.0000 max 0.017   acc 1.000   174.6s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6914 -> 0.0678   med -0.0000 max 0.016   acc 1.000    13.7s   PASS
Selected 10 classes; per-class cached counts: min=67, median=68, max=73

=== ILSVRC__imagenet-1k_51200t_2048v_auto_c58e22ff2538  arm=eval  (32 images, 10 classes, (160, 160), seed=43) ===
  AlexNet    cpu   eval   chance 2.3026   2.5804 -> 0.1659   med -0.0000 max 5.284   acc 0.969    84.4s   PASS
  AlexNet    cuda  eval   chance 2.3026   2.4588 -> 0.2928   med -0.0000 max 8.998   acc 0.969     9.6s   PASS
  GoogLeNet  cpu   eval   chance 3.6841   3.6929 -> 0.1246   med -0.0000 max 0.227   acc 1.000   149.6s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6906 -> 0.1592   med -0.0000 max 0.893   acc 0.969    13.7s   PASS
Selected 10 classes; per-class cached counts: min=3, median=4, max=5

=== ILSVRC__imagenet-1k_1024t_256v_auto_bdedb67a1a9e  arm=eval  (32 images, 10 classes, (160, 160), seed=43) ===
  AlexNet    cpu   eval   chance 2.3026   2.5980 -> 0.0258   med -0.0000 max 0.660   acc 1.000    84.9s   PASS
  AlexNet    cuda  eval   chance 2.3026   2.6655 -> 0.0230   med -0.0000 max 0.688   acc 1.000     9.6s   PASS
  GoogLeNet  cpu   eval   chance 3.6841   3.6865 -> 0.1069   med 0.0001 max 2.973   acc 0.969   153.1s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6918 -> 0.0170   med -0.0000 max 0.024   acc 1.000    13.7s   PASS

OVERALL: all 12 cells learned -- both networks learn from real images on every device and arm tested, on every cached subset.
```

```
===== SEED 44 =====
torch 2.10.0+cu128   cuda available: True   gpu: NVIDIA RTX A1000 6GB Laptop GPU
devices: ['cpu', 'cuda']
caches:  ['ILSVRC__imagenet-1k_51200t_16384v_auto_cf2d39fe2ecf', 'ILSVRC__imagenet-1k_51200t_2048v_auto_c58e22ff2538', 'ILSVRC__imagenet-1k_1024t_256v_auto_bdedb67a1a9e']
Selected 10 classes; per-class cached counts: min=68, median=69, max=73

=== ILSVRC__imagenet-1k_51200t_16384v_auto_cf2d39fe2ecf  arm=eval  (32 images, 10 classes, (160, 160), seed=44) ===
  AlexNet    cpu   eval   chance 2.3026   2.5379 -> 0.0099   med 0.0000 max 0.137   acc 1.000    87.4s   PASS
  AlexNet    cuda  eval   chance 2.3026   2.4831 -> 0.2141   med 0.0000 max 6.226   acc 0.969     9.9s   PASS
  GoogLeNet  cpu   eval   chance 3.6841   3.6864 -> 0.0027   med -0.0000 max 0.022   acc 1.000   190.0s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6854 -> 0.0565   med 0.0000 max 0.354   acc 1.000    13.8s   PASS
Selected 10 classes; per-class cached counts: min=67, median=68, max=73

=== ILSVRC__imagenet-1k_51200t_2048v_auto_c58e22ff2538  arm=eval  (32 images, 10 classes, (160, 160), seed=44) ===
  AlexNet    cpu   eval   chance 2.3026   2.4755 -> 0.0390   med 0.0000 max 0.891   acc 0.969    74.3s   PASS
  AlexNet    cuda  eval   chance 2.3026   2.4600 -> 0.0000   med -0.0000 max 0.000   acc 1.000     9.6s   PASS
  GoogLeNet  cpu   eval   chance 3.6841   3.6863 -> 0.6680   med -0.0000 max 8.470   acc 0.844   283.0s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6857 -> 0.0028   med 0.0000 max 0.015   acc 1.000    13.7s   PASS
Selected 10 classes; per-class cached counts: min=3, median=4, max=5

=== ILSVRC__imagenet-1k_1024t_256v_auto_bdedb67a1a9e  arm=eval  (32 images, 10 classes, (160, 160), seed=44) ===
  AlexNet    cpu   eval   chance 2.3026   2.7173 -> 0.5489   med -0.0000 max 14.860   acc 0.938    70.7s   PASS
  AlexNet    cuda  eval   chance 2.3026   2.5138 -> 0.2108   med -0.0000 max 5.930   acc 0.938     9.6s   PASS
  GoogLeNet  cpu   eval   chance 3.6841   3.6836 -> 0.4870   med -0.0000 max 8.481   acc 0.906   176.4s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6852 -> 0.0032   med -0.0000 max 0.000   acc 1.000    13.8s   PASS

OVERALL: all 12 cells learned -- both networks learn from real images on every device and arm tested, on every cached subset.
```

## What this **does not** show

- **It is not convergence.** Every cell memorises 32 fixed images; beating chance over a *dataset*
  is the separate question `P2-14`/`P2-11` settled with
  [E030](./E030-googlenet-converged-run.md)/[E031](./E031-alexnet-adam-converges-sgd-pinned-at-chance.md).
- **`arm=eval` only.** Nothing here bears on `P2-15` (does augmentation block memorisation?), which
  needs `--arm both`.
- **`lr=1e-3` is Adam's `lr` inside `run_cell()`.** It is unrelated to the SGD `lr` swept in
  E033–E038; neither finding transfers to the other.
- **Three seeds, not a distribution.** 36/36 is strong evidence the default is no longer in the
  failure band, not proof that no seed can fail. E039's failures were at a different `lr`.
- **The `--image_size`↔constructor coupling is documented, not removed.** 160 vs 227 still changes
  `fc1`'s shape and the init draw (AlexNet 30.0 M vs 58.3 M params), so a resolution ablation is
  still not possible with this flag alone. `P2-28` accepts documentation; decoupling remains open.
- **Runs must stay serial.** Two concurrent `check_learn.py` processes contend for the same GPU and
  the CPU cells' timings (and, per E039, occasionally their verdicts) become unreliable.

## Verdict

`P2-28` **resolved**: `lr=1e-3` is the default, named in the `argparse` comment, with a ≥2× margin
on both networks across 36 cells. Cards that previously rested on a single unseeded `check_learn`
run are re-stated in `KANBAN.md` against E039 + E040 rather than E023.
