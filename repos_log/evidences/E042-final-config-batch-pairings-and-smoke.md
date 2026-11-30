# E042 - final CONFIG batch pairings align with measured 6 GB-card runs

| | |
|---|---|
| **Status** | CONFIRMED - resolves `P2-26` and the throughput part of `P3-13` |
| **Cards** | `P2-26`, `P3-13` |
| **Command** | see §Commands |
| **Host** | `LX0350043`, RTX A1000 6GB Laptop GPU (sm_86), driver 535.309.01, torch 2.10.0+cu128, container `ppg-p126` from `ppg-gpu:latest` |
| **First recorded** | 2026-11-30 |

## Why this experiment exists

P2-26 requires one of two outcomes: measure both networks at the baked batch size on a
card with enough VRAM, or reduce the CONFIG to the batch sizes already measured with a
comment naming the card class. The second outcome is chosen here.

E030 and E031 already measured converged runs on this 6 GB card:

- GoogLeNet: `batch_size=64`, `eval_batch_size=128`, `lr=1e-4`, 227 px, 16-mixed.
- AlexNet: `batch_size=32`, `eval_batch_size=64`, `lr=3e-4`, 227 px, 16-mixed.

The final scripts previously shipped larger unmeasured values: 128/192 for GoogLeNet and
96/128 for AlexNet. This file records the correction and the final-script smoke verification.

## Commands

```bash
docker exec ppg-p126 bash -lc 'cd /workspace && python probes/check_hardware.py'
docker exec ppg-p126 bash -lc 'cd /workspace && python AlexNet/train_final.py --smoke'
docker exec ppg-p126 bash -lc 'cd /workspace && python GoogLeNet/train_final.py --smoke'
```

## Result

The CONFIG pairings now match the measured 6 GB-card runs:

| Network | lr | train batch | eval batch | Evidence |
|---|---:|---:|---:|---|
| AlexNet | `3e-4` | 32 | 64 | E031 |
| GoogLeNet | `1e-4` | 64 | 128 | E030 |

Both parameterless final scripts launched with 16-mixed on the GPU and completed `Trainer.fit()`
through two smoke epochs.

Key raw results:

```text
AlexNet:
  device    = cuda:0 (NVIDIA RTX A1000 6GB Laptop GPU)
  precision = 16-mixed
  val_acc   = 16.6667
  checkpoint = /workspace/AlexNet/checkpoints/alexnet_final.ckpt

GoogLeNet:
  device    = cuda:0 (NVIDIA RTX A1000 6GB Laptop GPU)
  precision = 16-mixed
  val_acc   = 8.3333
  checkpoint = /workspace/GoogLeNet/checkpoints/googlenet_final.ckpt
```

## What this does not show

The smoke runs use 1024 train / 256 val samples, 10 classes, and 2 epochs. They verify the
updated final-script pipeline and mixed-precision GPU path, not convergence at the final CONFIG.
The measured lr/batch pairings remain the convergence evidence in E030/E031.
