# Reproducing the optical experiments

## What constitutes a run

One run trains a shared stack of diffractive surfaces for a specified set of wavelength-dependent target matrices. For square trainable layers, the parameter count is `N = K M²`, with K layers and M pixels per side. For W independent full-dimensional targets, the nominal demand is `D = 2 W Ni No`. The runner accepts `Ni_side` and `No_side`. A side length of five corresponds to 25 input or output modes. For example, K=8, M=48, W=4 and Ni=No=25 give N/D=3.6864. Read the saved configuration for geometry, apertures, encoding, target seed, training seed, optimizer budget and gain convention before comparing error values.

| Stage | Accepted runs | Experimental purpose |
|---|---:|---|
| 1 | 14 | Pilot open-boundary and numerical checks |
| 2 | 177 | Main capacity, precision, architecture, covariance, budget and tolerance sweep |
| 3 | 24 | Held-out geometries and dimensions |
| 4 | 46 | Longer schedules, repeated seeds, bandwidth, noise ceilings and Jacobian controls |
| 5 | 91 | Grid convergence, clamp/precision, probe transition, substitution, covariance transfer and frozen gain |
| 6 | 43 | Refinement-aware optimization, common grids, matched gain and Jacobian controls |
| 7 | 44 | Matched arithmetic, optical boundary mechanisms and prospective image sizing |
| 8 | 266 | Optical controls and image experiments. The six image cohorts contain 24, 36, 39, 45, 60 and 48 runs; the final five cohorts retain 228 operators. |
| 9 | 52 | Four-seed prospective extrapolation, fixed spectral coordinate, capacity–bit comparisons and matched fields of view |
| 10 | 18 | M=48/72/96, training q=1/2, seeds 701–703, fixed K=8, W=4, B=8 and spectral coordinate 16.8 |

Sum accepted run IDs to obtain 775. Seven diagnostic retrainings are counted separately in `experiments/open_suite/analysis/FINAL_MASTER_STATS.json`. The q parameter changes subpixel quadrature resolution. A single saved mask can be evaluated at five q values. These are paired evaluations of one trained device. Refit and frozen complex gain also measure different experimental conditions.

## Set up the environment and inputs

Use a 64-bit Python 3.11 or 3.13 virtual environment. For CPU verification, from the repository root on Linux:

```sh
python3 -m venv ../optical-env
. ../optical-env/bin/activate
python -m pip install numpy==2.1.3
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
```

On Windows, use a fresh environment to avoid conflicts between numerical runtimes:

```powershell
py -3.13 -m venv ..\optical-env
$python = (Resolve-Path ..\optical-env\Scripts\python.exe).Path
& $python -m pip install numpy==2.1.3
& $python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='1'
```

Use `& $python` for the Python commands below in PowerShell. GPU training requires a CUDA-enabled PyTorch build compatible with the training machine. See `experiments/open_suite/ENVIRONMENT_PORTABLE.json` for the recorded software and accelerator families.

From repository root:

```sh
python tools/check_release.py --strict
python tools/fetch_idx.py ../optical-idx
python tools/fetch_idx.py ../optical-idx --offline
```

The downloader verifies all six original gzip archives by SHA-256. Together they occupy 63.6 MB outside Git. Each of MNIST, Fashion-MNIST and Kuzushiji-MNIST supplies a training and test set of image fields. Labels are unnecessary for linear-operator synthesis. Keep the release’s PCA basis, second moments, fitted gains, masks and prediction locks together. Regenerating a PCA basis in another coordinate convention can change a replay even if the subspace is equivalent.

## Verify the results

Run these commands from the **repository root**. Leave Python assertions enabled. The aggregate verifier writes its new JSON into a temporary directory and compares it with the reference using the experiment’s field-specific absolute and relative tolerances. It requires the six raw input archives. The standalone replay commands provide more targeted diagnostics.

```sh
python experiments/open_suite/verification/verify_aggregate.py --dataset_cache_dir ../optical-idx
python experiments/open_suite/verification/test_load_run_aggregation.py --project_root experiments
python experiments/open_suite/verification/replay_step8e_image_optics.py --project_root experiments --dataset_cache_dir ../optical-idx --require_raw_data --require_step8f --require_step8g --require_step8h --require_step8i
python experiments/open_suite/verification/replay_archived_masks.py --project_root experiments --include_step6 --include_step9 --include_step10 --step10_full_replay
```

Expected endpoints are aggregate parity across 775 accepted runs, matched modern/legacy metric handling, 228 replayed image operators, and 18 Step 10 masks evaluated at q=1/2/3/4/6. The last command also exercises the earlier archived mask sets. Grid replay can be CPU-intensive. Keep the cache and all new outputs outside the clean release. For a separate aggregate file retain the explicit output argument:

```sh
python experiments/open_suite/evaluate_final_suite.py --project_root experiments --dataset_cache_dir ../optical-idx --require_raw_data --out_json ../recomputed-stats.json
```

For a single numerical trace, start with a run ID in a stage result, identify its configuration and retained mask, follow the corresponding field in `evaluate_final_suite.py`, then locate the cell or slope in the reference aggregate. For example, `step10_fine_grid_scaling.cells.M48_qtr1.by_q` groups three seeds at each evaluation grid. Preserve the original log-space mean and t interval across independent seeds. Distinguish uncertainty across seeds from changes induced by evaluating the same mask at a different grid.

## Train a new device

From the repository root, this short job exercises propagation, optimization and checkpoint writing:

```sh
python experiments/open_suite/open_optical_runner.py --run_id smoke --out_dir ../optical-smoke --prop_mode rs_exact --K 2 --M_layer 16 --Ni_side 3 --No_side 3 --W 2 --B 8 --seed 1 --epochs 1 --batch_size 4 --train_samples 8 --save_checkpoint
```

Look for a PASS `result.json` and `last.pt` in the new directory. Read the saved input arguments, actual device, finite errors and timings. The original training checkpoints can be generated locally. For independent forward replay, the compact NPZ experiment artifacts are already available.

## Reconstruct the training campaigns

From repository root run `python tools/prepare_training.py ../optical-training`. It prepares an independent work directory, reconstructs 14/177/24/46 queue entries from accepted Step 1–4 records, and supplies a four-entry queue for the Step 5 checkpoint dependencies. Queue preparation starts no training.

From the prepared directory on POSIX:

```sh
cd ../optical-training
export D2NN_DATASET_CACHE="$(cd ../optical-idx && pwd)"
python patch_controls/pilot_queue_worker.py --queue training_queues/step1.json --out_root fresh/step1 --gpu 0
python open_suite/polite_queue_worker.py --queue training_queues/step2.json --out_root open_suite/results --gpu 0
python open_suite/polite_queue_worker.py --queue training_queues/step3.json --out_root fresh/step3 --gpu 0
python open_suite/polite_queue_worker.py --queue training_queues/step4.json --out_root fresh/step4 --gpu 0
```

On PowerShell use `$env:D2NN_DATASET_CACHE=(Resolve-Path ../optical-idx).Path` after changing directory. These are full-budget jobs. The Step 2 original rows live at `open_suite/results/merged/<id>/`; the new worker writes to `open_suite/results/<id>/`. Verify all accepted IDs and statuses before comparing aggregates. Newly trained GPU models can differ across software, accelerator and arithmetic implementations.

**Step 5 checkpoint dependencies.** To run only the four parent jobs, use `python open_suite/polite_queue_worker.py --queue training_queues/step5_parents.json --out_root open_suite/results --gpu 0` in the prepared directory. Expect `result.json` and `last.pt` for M36/W4, M36/W8, M48/W10 and M48/W15, all continuous-height, seed 0. P1 reads all four; P6 reads M48/W10. A worker resumes by skipping PASS rows. If a prior attempt lost its checkpoint, move its directory aside in the disposable tree and rerun the corresponding queue entry.

**Steps 5–8.** Each stage has a directory under `open_suite/stepN_experiments/`. Use Linux/CUDA for drivers that depend on `/tmp` or `nvidia-smi`. Read each driver's `--help` and its case definitions. P1 splits cases with `--node alex` and `--node cagatay`; these labels select work groups on the local machine. Step 6 refinement-aware training uses seeds 0 and 1. Step 7 separates matched arithmetic, gap/split and mechanism controls. For Step 8 image cohorts, use the matching encoding, verified dataset cache, canonical PCA basis, locks, shard selector and merge operation. Use the archived-matrix scorer for a frozen-operator test.

**Steps 9–10.** The prospective driver is `open_suite/step9_experiments/run_step9_prospective.py`. Use the recorded lock, separate shard output files, and its `--merge --shard_files ...` mode. Step 10 uses `open_suite/step10_experiments/step10_fine_grid_scaling.py`: `--smoke_vram` exercises memory requirements and `--run` starts training. Keep the original locks intact. Script-relative output paths can include masks even when a separate JSON destination is given. Work in the disposable copy. Move prepopulated result files aside for the stage being retrained if the driver's resume code would otherwise skip those jobs. Check the union of run IDs, duplicated rows and lock hashes before treating a campaign as complete.

## Earlier simulator

`legacy/experimental_agent/` contains the earlier periodic simulator, sweep and tests. Its environment is described in `legacy/environment.yml` and `legacy/requirements.txt`. The dated training table has 2,610 records, of which 1,239 have `in_capacity_dataset=true`. The 36 narrowband controls under `legacy/band25k_20260913/` feed `experiments/open_suite/analyze_band25k_legacy.py`. Run that summary script from a disposable full checkout since it writes a new summary JSON. Keep periodic-boundary records and their normalization separate from the open-boundary inventory.

When recording a reproduction, include the commit, run IDs, dataset and lock hashes, hardware, software, gain convention, grid, tolerance and maximum observed differences. Identify whether you checked saved files, replayed a frozen model or trained a new one.
