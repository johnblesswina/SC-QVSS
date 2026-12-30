#!/bin/sh
# Reproduces the simulated and calculated results and the figures in the paper (a few minutes on a recent laptop).
set -e
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1; PY=${PYTHON:-python3}
$PY src/device_noise.py       # error rates from calibration snapshots
$PY src/tumour_exp.py         # check after combining
$PY src/tumour_pershare.py    # check each share
$PY src/security.py           # Supplementary Figure S5
$PY src/qkd_compare.py        # region protection over QKD, AES key cost
$PY src/semantic.py           # Supplementary Table S8
$PY src/final_exp.py          # Table 2, whole-mask and QKD costs
$PY src/unprotected.py        # unprotected reference
$PY src/visuals.py            # images, SSIM, share statistics (Supplementary Tables S1-S2)
$PY src/loss_tolerant.py      # masks from arrived qubits: secrecy check, simulation, cost (Figure 6, Supplementary Tables S5-S6)
$PY src/intervals.py          # confidence intervals (Supplementary Table S3)
$PY src/error_sweep.py        # comparison over a range of error rates (Supplementary Table S4)
$PY src/shuffle.py            # why the mask qubits are shuffled (Supplementary Table S7)
$PY src/mri.py                # second dataset, brain MRI (Supplementary Table S9)
$PY src/complexity.py       # classical work and run time (Supplementary Table S11)
$PY src/figures.py            # Figures 1-6, S1-S6
