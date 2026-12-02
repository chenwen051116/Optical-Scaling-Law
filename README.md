# Optical Scaling Law Experiments

Training and verification code for wavelength-multiplexed diffractive optical processors. A shared set of diffractive layers learns a different complex linear transformation at each wavelength. The experiments measure how the resulting operator error varies with the number of trainable pixels, wavelength count, phase precision, geometry, calibration and numerical resolution.

**[Experiment walkthrough and commands](AGENTS.md)** · [Reference statistics](experiments/open_suite/analysis/FINAL_MASTER_STATS.json) · [Prediction lock](experiments/open_suite/analysis/PREREGISTERED_PREDICTIONS.json)

| Location | Contents |
|---|---|
| `experiments/experimental_agent/src/` and `experiments/open_suite/` | Optical model, training runner, experiment drivers, statistical analysis and replay tests |
| `experiments/patch_controls/` and `experiments/open_suite/results*/` | Accepted run records, controls, locked predictions, trained mask codes and optical operators |
| `legacy/` | Earlier periodic simulator, narrowband control measurements and historical training-point table |
| `tools/` | Release checksums, checksum-verified image downloads and preparation of retraining queues |

The current open-boundary inventory contains **775 training runs**. The 228 replayable image operators and 90 Step 10 mask/grid evaluations reuse trained devices. The historical CSV belongs to the earlier periodic-simulator campaign.

## Verify a checkout

From this repository's root with 64-bit Python 3.11 or later:

```sh
python tools/check_release.py --strict
python tools/fetch_idx.py ../optical-idx
```

After installing NumPy and PyTorch, rebuild and compare the aggregate:

```sh
python experiments/open_suite/verification/verify_aggregate.py --dataset_cache_dir ../optical-idx
```

The [walkthrough](AGENTS.md) includes the CPU environment, individual replay commands, GPU retraining steps and the procedure for regenerating intermediate checkpoints.
