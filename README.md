# AcousticPulse

Acoustic anomaly detection under changing operating conditions for the Methods and Applications of Artificial Intelligence course. The study compares source-only training with 1, 5 and 10 target-normal recordings on the DCASE 2024 Task 2 development fan, bearing and gearbox subsets.

## Current status

The recording-level partition generator, MFCC/Isolation Forest baseline and score evaluator are implemented. The DCASE autoencoder, PANNs detector, full experiments, demonstration and final report remain to be completed. No benchmark results have been generated yet.

## Setup and data

Use Python 3.12 and create a virtual environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download and extract the fan, bearing and gearbox archives from [DCASE 2024 Task 2 development data](https://zenodo.org/records/10902294) into `data/`, so each machine directory contains `train/` and `test/` WAV files. The dataset is CC BY-NC-SA 4.0; consult the dataset record for terms and citation. Data and model artifacts are not committed.

The download script fetches the three archives (about 931 MB), verifies their published MD5 checksums and extracts them into that layout, skipping machines already present:

```sh
python scripts/download_data.py data
```

Generate hashed manifests and partitions:

```sh
python -m acousticpulse.protocol data results/partitions
```

The command rejects unrecognised filenames, abnormal training data, duplicate audio content and insufficient target examples. It reserves 10% of source-normal training clips for calibration per machine and section. Seeds 11, 22 and 33 each generate nested target sets of 0, 1, 5 and 10 clips; the same manifest must be used by all methods.

Run one classical experiment and evaluate its held-out scores:

```sh
python -m acousticpulse.classical data results/partitions/seed-11_target-0.csv results/mfcc/seed-11_target-0 --seed 11
python -m acousticpulse.evaluate results/mfcc/seed-11_target-0/scores.csv results/mfcc/seed-11_target-0/metrics.csv
```

Repeat for each seed and target count. Scores increase with anomaly likelihood. The 95th percentile of source-normal calibration scores sets the threshold separately per machine, section and fitted model; decisions use `score > threshold`. The evaluator reports source, target and pooled AUC, standardised pAUC at FPR 0.1, recall and FPR. DCASE's official pAUC uses pooled domains; domain-specific pAUC here is additional analysis. These selected-subset metrics are not a challenge ranking.

Run protocol tests with `python -m unittest discover -s tests -v`. See [the project protocol](docs/protocol.md) for remaining work, references and interpretation.
