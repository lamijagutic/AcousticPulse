# AcousticPulse

Acoustic anomaly detection under changing operating conditions for the Methods and Applications of Artificial Intelligence course. The study compares source-only training with 1, 5 and 10 target-normal recordings on the DCASE 2024 Task 2 development fan, bearing and gearbox subsets.

## Current status

The verified data download, recording-level partition generator, MFCC/Isolation Forest baseline and score evaluator are implemented. The MFCC/Isolation Forest baseline has been run on all 12 partitions (seeds 11, 22 and 33 with 0, 1, 5 and 10 target clips); see [preliminary MFCC results](#preliminary-mfccisolation-forest-results). The DCASE autoencoder, PANNs detector, their experiments, verification against the DCASE evaluator, the demonstration and the final report remain to be completed.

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

Run and evaluate every seed and target count:

```sh
for s in 11 22 33; do for t in 0 1 5 10; do
  n=seed-${s}_target-$t
  python -m acousticpulse.classical data results/partitions/$n.csv results/mfcc/$n --seed $s
  python -m acousticpulse.evaluate results/mfcc/$n/scores.csv results/mfcc/$n/metrics.csv
done; done
```

Scores increase with anomaly likelihood. The 95th percentile of source-normal calibration scores sets the threshold separately per machine, section and fitted model; decisions use `score > threshold`. The evaluator reports source, target and pooled AUC, standardised pAUC at FPR 0.1, recall and FPR. DCASE's official pAUC uses pooled domains; domain-specific pAUC here is additional analysis. These selected-subset metrics are not a challenge ranking.

## Preliminary MFCC/Isolation Forest results

Target-domain AUC, mean ± standard deviation over seeds 11, 22 and 33 (50 normal and 50 anomalous test clips per machine and domain):

| Machine | 0 target clips | 1 | 5 | 10 |
|---|---|---|---|---|
| bearing | 0.597 ± 0.006 | 0.596 ± 0.022 | 0.583 ± 0.036 | 0.594 ± 0.017 |
| fan | 0.501 ± 0.019 | 0.525 ± 0.024 | 0.509 ± 0.040 | 0.510 ± 0.028 |
| gearbox | 0.688 ± 0.028 | 0.700 ± 0.037 | 0.695 ± 0.003 | 0.684 ± 0.023 |

- The baseline separates normal and anomalous clips only weakly (source and target AUC 0.50–0.70).
- Adding up to 10 target-normal clips to the fitting data produces no change larger than the variation between seeds. They make up about 1% of the fitting data, and the threshold is calibrated on source-normal clips only.
- The source-calibrated threshold transfers poorly to the target domain. For fan, target FPR is about 0.57 at every target count against 0.05 in the source domain; for gearbox, target FPR is 0 but target recall is only 0.03–0.05.

On an Apple M5 laptop (16 GB, Python 3.12), MFCC extraction takes a median of 3.1 ms per 10-second clip (95th percentile 8.5 ms), scoring takes 0.5 ms per clip, and each fitted model is 0.9–1.0 MB. Timing excludes one-off library warm-up.

These results cover one lightweight comparison method only. They do not answer the study question for the DCASE autoencoder or the PANNs detector, and they are not a challenge ranking. Result files are generated locally under `results/` and are not committed.

Run protocol tests with `python -m unittest discover -s tests -v`. See [the project protocol](docs/protocol.md) for remaining work, references and interpretation.

## Preliminary PANNs/kNN results

Each clip is represented by a frozen PANNs CNN14 (32 kHz) embedding and scored by its cosine distance to the nearest fit clip (k = 1). The network is not trained on the challenge data. It needs `Cnn14_mAP=0.431.pth` from [Zenodo record 3987831](https://zenodo.org/records/3987831) in `~/panns_data/`.

```sh
python -m acousticpulse.panns_knn data results/partitions/seed-11_target-0.csv results/panns/seed-11_target-0
python -m acousticpulse.evaluate results/panns/seed-11_target-0/scores.csv results/panns/seed-11_target-0/metrics.csv
python scripts/summarize_metrics.py results/panns
```

Target-domain AUC, mean ± standard deviation over seeds 11, 22 and 33 (50 normal and 50 anomalous test clips per machine and domain):

| Machine | 0 target clips | 1 | 5 | 10 |
|---|---|---|---|---|
| bearing | 0.681 ± 0.010 | 0.681 ± 0.010 | 0.681 ± 0.010 | 0.680 ± 0.010 |
| fan | 0.588 ± 0.003 | 0.606 ± 0.028 | 0.612 ± 0.032 | 0.677 ± 0.000 |
| gearbox | 0.638 ± 0.010 | 0.641 ± 0.004 | 0.642 ± 0.005 | 0.649 ± 0.011 |

- PANNs/kNN exceeds MFCC/Isolation Forest on bearing and fan target AUC and falls below it on gearbox.
- Target clips help where the domain shift is largest: on fan, target AUC rises from 0.588 to 0.677 and target FPR falls from 0.61 to 0.05 as 0 to 10 target clips are added. Bearing, which shows no source/target shift in the embeddings, does not change.
- A 16 kHz CNN14, k = 5, separate source/target search, embedding standardisation and frame-level scoring were also tested; none improves on this configuration across all machines. Settings and results are in [the PANNs experiment log](docs/panns_experiments.md).

On a Windows laptop CPU (Python 3.12), embedding all 3600 clips takes about 35 minutes and is done once; the embeddings are cached, so each of the 12 partitions then takes under a minute. The checkpoint is 312 MB.

These results cover the frozen PANNs detector only and are not a challenge ranking. With 10 target clips every seed uses the same target recordings, so fan has no spread across seeds.