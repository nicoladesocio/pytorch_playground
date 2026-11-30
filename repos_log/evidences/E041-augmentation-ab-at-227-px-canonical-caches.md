# E041 - augmentation A/B at 227 px: both arms pass on canonical caches

| | |
|---|---|
| **Status** | CONFIRMED - resolves `P2-15`. |
| **Cards** | `P2-15` |
| **Command** | `docker exec ppg-dev bash -lc 'cd /workspace && for seed in 42 43 44; do python probes/check_learn.py --device cuda --cache 51200t --arm both --lr 1e-3 --image-size 227 --steps 200 --batch 32 --classes 10 --seed $seed || exit $?; done'` |
| **Host** | `LX0350043`, RTX A1000 6GB Laptop GPU (sm_86), driver 535.309.01, torch 2.10.0+cu128, container `ppg-dev` from `ppg-gpu:latest` |
| **First recorded** | 2026-11-30 |

## Why this experiment exists

`P2-15` asks whether training-time augmentation blocks memorisation. The earlier close
([E029](./E029-augmentation-ab-both-arms-identical-images.md)) was invalid: the eval and train
arms used different batches and the batch was not seeded. [E032](./E032-check-learn-probe-bugs-and-lr-sensitivity.md)
fixed both bugs and established `lr=1e-3` as a stable probe baseline.

This run uses the corrected probe, 227 px, the real `ImageNetSubsetDataset` transform, and one
fixed 32-image PIL batch per cache outside the arm loop. The eval arm uses the fixed transformed
tensor; the train arm re-applies the real training transform to the same PIL images at every step.

## Commands

Run serially, one seed per process:

```bash
docker exec ppg-dev bash -lc 'cd /workspace && python probes/check_learn.py \
  --device cuda --cache 51200t --arm both --lr 1e-3 --image-size 227 \
  --steps 200 --batch 32 --classes 10 --seed 42'

docker exec ppg-dev bash -lc 'cd /workspace && python probes/check_learn.py \
  --device cuda --cache 51200t --arm both --lr 1e-3 --image-size 227 \
  --steps 200 --batch 32 --classes 10 --seed 43'

docker exec ppg-dev bash -lc 'cd /workspace && python probes/check_learn.py \
  --device cuda --cache 51200t --arm both --lr 1e-3 --image-size 227 \
  --steps 200 --batch 32 --classes 10 --seed 44'
```

## Result

| Seed | 16384-val cache | 2048-val cache | Total |
|---|---|---|---|
| 42 | 4/4 PASS | 4/4 PASS | 8/8 |
| 43 | 4/4 PASS | 4/4 PASS | 8/8 |
| 44 | 4/4 PASS | 4/4 PASS | 8/8 |
| **Total** | **12/12** | **12/12** | **24/24** |

The 24 cells cover AlexNet and GoogLeNet, both eval and train arms, and both canonical
51,200-sample caches. No seed produced an augmentation-arm failure.

## Raw output

```text
=== seed=42 ===
torch 2.10.0+cu128   cuda available: True   gpu: NVIDIA RTX A1000 6GB Laptop GPU
devices: ['cuda']
caches:  ['ILSVRC__imagenet-1k_51200t_16384v_auto_cf2d39fe2ecf', 'ILSVRC__imagenet-1k_51200t_2048v_auto_c58e22ff2538']

=== ILSVRC__imagenet-1k_51200t_16384v_auto_cf2d39fe2ecf  arm=eval  (32 images, 10 classes, (227, 227), seed=42) ===
  AlexNet    cuda  eval   chance 2.3026   3.1352 -> 0.1214   med -0.0000 max 3.807   acc 0.969    25.0s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6925 -> 0.0154   med 0.0000 max 0.485   acc 1.000    29.7s   PASS

=== ILSVRC__imagenet-1k_51200t_16384v_auto_cf2d39fe2ecf  arm=train  (32 images, 10 classes, (227, 227), seed=42) ===
  AlexNet    cuda  train  chance 2.3026   3.1352 -> 0.2577   med 0.0029 max 4.941   acc 0.906    59.7s   PASS
  GoogLeNet  cuda  train  chance 3.6841   3.6928 -> 0.4901   med 0.0000 max 3.486   acc 0.906    75.5s   PASS

=== ILSVRC__imagenet-1k_51200t_2048v_auto_c58e22ff2538  arm=eval  (32 images, 10 classes, (227, 227), seed=42) ===
  AlexNet    cuda  eval   chance 2.3026   3.5377 -> 0.0023   med -0.0000 max 0.075   acc 1.000    24.5s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6932 -> 0.2392   med 0.0000 max 7.331   acc 0.969    29.7s   PASS

=== ILSVRC__imagenet-1k_51200t_2048v_auto_c58e22ff2538  arm=train  (32 images, 10 classes, (227, 227), seed=42) ===
  AlexNet    cuda  train  chance 2.3026   3.5377 -> 0.2846   med 0.0081 max 4.286   acc 0.906    57.8s   PASS
  GoogLeNet  cuda  train  chance 3.6841   3.6945 -> 0.1271   med 0.0000 max 0.889   acc 0.969    64.5s   PASS

OVERALL: all 8 cells learned -- both networks learn from real images on every device and arm tested, on every cached subset.

=== seed=43 ===
  AlexNet    cuda  eval   chance 2.3026   2.5483 -> 0.1735   med -0.0000 max 5.544   acc 0.969    25.1s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6865 -> 0.1020   med -0.0000 max 0.088   acc 1.000    29.9s   PASS
  AlexNet    cuda  train  chance 2.3026   2.5485 -> 1.1511   med 0.1063 max 7.593   acc 0.719    74.1s   PASS
  GoogLeNet  cuda  train  chance 3.6841   3.6875 -> 0.1424   med 0.0126 max 0.713   acc 0.969    82.4s   PASS
  AlexNet    cuda  eval   chance 2.3026   2.4788 -> 0.0079   med -0.0000 max 0.115   acc 1.000    24.5s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6817 -> 0.0011   med -0.0000 max 0.009   acc 1.000    29.7s   PASS
  AlexNet    cuda  train  chance 2.3026   2.4783 -> 0.0930   med 0.0003 max 1.634   acc 0.969    82.5s   PASS
  GoogLeNet  cuda  train  chance 3.6841   3.6810 -> 0.0918   med 0.0008 max 1.898   acc 0.969    42.8s   PASS

OVERALL: all 8 cells learned -- both networks learn from real images on every device and arm tested, on every cached subset.

=== seed=44 ===
  AlexNet    cuda  eval   chance 2.3026   2.6290 -> 0.5075   med -0.0000 max 12.468   acc 0.938    19.8s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6896 -> 0.1811   med 0.0000 max 3.621   acc 0.938    23.9s   PASS
  AlexNet    cuda  train  chance 2.3026   2.6286 -> 0.5510   med 0.0184 max 4.437   acc 0.750    38.1s   PASS
  GoogLeNet  cuda  train  chance 3.6841   3.6889 -> 0.2579   med 0.0005 max 1.701   acc 0.875    42.8s   PASS
  AlexNet    cuda  eval   chance 2.3026   2.6628 -> 0.0099   med 0.0000 max 0.307   acc 1.000    19.5s   PASS
  GoogLeNet  cuda  eval   chance 3.6841   3.6845 -> 0.0128   med -0.0000 max 0.066   acc 1.000    23.8s   PASS
  AlexNet    cuda  train  chance 2.3026   2.6629 -> 0.0973   med 0.0002 max 1.682   acc 0.969    35.3s   PASS
  GoogLeNet  cuda  train  chance 3.6841   3.6845 -> 0.4011   med 0.0000 max 5.280   acc 0.875    44.8s   PASS

OVERALL: all 8 cells learned -- both networks learn from real images on every device and arm tested, on every cached subset.
```

## What this does not show

- It does not run a held-out validation set; this is the `check_learn.py` fixed-batch memorisation
  probe, not convergence on a training run.
- It does not cover CPU or the sparse 1024-sample cache. The card requires the canonical
  51,200-sample caches and this run is scoped to those.
- It does not isolate augmentation as the only variable under all possible image domains. It does
  show that augmentation does not block memorisation on both canonical caches at 227 px at seeds
  42, 43, and 44.
