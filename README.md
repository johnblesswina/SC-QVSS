# Quantum image sharing: direct qubits or quantum key distribution?

Code for "Loss-tolerant quantum visual secret sharing lets receivers check image shares but does not outperform compressed quantum key distribution" (in preparation).

Code and results for SC-QVSS (share-checked quantum visual secret sharing) and its comparison with QKD-based sharing. The two ways to share a grayscale image among three parties, all of whom are needed to recover it, are:

- **SC-QVSS (direct):** image shares are sent as qubits, protected by error-detecting linear codes. Masks are built only from qubits that arrive. Each party checks its own share, and the last share is released only after the first two pass their tests.
- **QKD-based:** keys come from BB84 quantum key distribution, and the image is compressed (JPEG 2000) and shared classically.

Everything is simulated. Error rates come from calibration snapshots stored in `qiskit-ibm-runtime`; no quantum hardware or IBM account is used.

## Run

Tested with Python 3.11 on macOS.

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    # download the images: see data/README.md
    sh run_all.sh

A full run takes a few minutes and overwrites `results/` and `figures/`.

To repeat the ultrasound tests on 200 further patients with unchanged settings (the confirmation test), run `sh run_confirm.sh` afterwards. It writes to `results_confirm/`.

## Files

| Script (`src/`) | What it does |
|---|---|
| `device_noise.py` | Error rates of six processors from calibration snapshots |
| `planner.py`, `pershare.py` | Code search and share sender: check after combining, check each share |
| `common.py` | Shared settings, image loading, saliency |
| `tumour_exp.py`, `tumour_pershare.py` | Region protection on ultrasound: 100 tuning and 200 test patients |
| `security.py` | Share secrecy, test qubits, authentication, position hiding |
| `qkd_compare.py` | QKD cost with finite-key bound; region protection over QKD |
| `semantic.py` | Masked semantic shares and Supplementary Table S8 |
| `final_exp.py` | Main comparison, with and without channel loss |
| `unprotected.py` | Reference: one unprotected qubit per bit per share |
| `visuals.py` | Shares and recovered images, SSIM, share statistics |
| `loss_tolerant.py` | Masks built from arrived qubits: secrecy check, single-qubit simulation, cost |
| `intervals.py` | 95% confidence intervals across patients |
| `error_sweep.py` | Main comparison for error rates from 0.1% to 5% |
| `shuffle.py` | Mask stage qubit by qubit with the shuffle, and an eavesdropper who measures one stretch of both masks |
| `mri.py` | Second dataset: the unchanged comparison on 200 brain MRI patients |
| `complexity.py` | XOR operations per pixel and run time against image size (times depend on the computer) |
| `figures.py` | Figures 1 to 6 and Supplementary Figures S1 to S6 |
| `confirm.py` | Compares the main and confirmation patients |

## Limits

- Security tests cover measure-and-resend attacks, not general attacks.
- The error rates describe local preparation and measurement. Fibre loss is modelled separately at 0.2 dB/km.
- This is research code. Do not use it to protect real patient data.

## Licence

Code: MIT. The image datasets are not part of this repository. The figures show resized and processed images from BUS-BRA (https://doi.org/10.5281/zenodo.8231412, CC BY 4.0), the brain tumor dataset of J. Cheng (https://doi.org/10.6084/m9.figshare.1512427.v8, CC BY 4.0) and general images distributed with scikit-image; these keep their own licences.
