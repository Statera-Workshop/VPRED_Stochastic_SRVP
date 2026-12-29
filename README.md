# VPRED_Stochastic_SRVP

**PAI-SG Phase 11 `SRVP` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| SRVP | `prediction.world_dynamics` | self_supervised (future frames are the target) | from_scratch, S budget | pass | 0.621 | 5 / 5 |

## Method

Residual latent dynamics with a separate content variable. Stochastic models are evaluated with the prior mean (one prediction, no best-of-N).

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Franceschi et al., Stochastic latent residual video prediction, ICML 2020

## Results

Data: Moving-FL36: two FashionLetters36 object crops moving with constant velocity and bouncing, 64x64 grey, observe 5 frames, predict 5; 512 fixed test sequences.

Value: skill = 1 - MSE / MSE of repeating the last observed frame (higher is better, 0 = no gain).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `vp_srvp` | 0.621 | 0.000 | 0.000 | 1.911 -> 1.062 | pass |
| 778 | `vp_srvp_s778` | 0.618 | 0.000 | 0.000 | 1.783 -> 1.060 | pass |
| 779 | `vp_srvp_s779` | 0.621 | 0.000 | 0.000 | 1.931 -> 1.070 | pass |
| 780 | `vp_srvp_s780` | 0.618 | 0.000 | 0.000 | 1.756 -> 1.077 | pass |
| 781 | `vp_srvp_s781` | 0.617 | 0.000 | 0.000 | 1.861 -> 1.066 | pass |

All 5 finished seeds: mean 0.619, range 0.617 - 0.621 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 3473409 |
| bs | 32 |
| eval_mse_model | 0.0145 |
| eval_mse_copy_last | 0.0381 |
| eval_mse_per_step | [0.0075, 0.0117, 0.015, 0.0179, 0.0203] |
| train_min | 5.6 |
| peak_vram_gb | 0.59 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `vp_srvp_model.pth` (13.9 MB), SHA-256 `ea6b78297bb9054ef0015e91f4a47d6fc6eaebfab4121a51399f8e2658adac53`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_vpred.py --model srvp --minutes 25 --name vp_srvp
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
