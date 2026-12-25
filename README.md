# AcousticPulse

Acoustic anomaly detection under changing operating conditions for the Methods and Applications of Artificial Intelligence course. The study compares source-only training with 1, 5 and 10 target-normal recordings on the DCASE 2024 Task 2 development fan, bearing and gearbox subsets.

## Current status

Implemented and run on all 12 partitions (seeds 11, 22 and 33 with 0, 1, 5 and 10 target clips):

- verified data download, recording-level partition generator and a shared score evaluator;
- MFCC/Isolation Forest baseline ([results](#mfccisolation-forest-results));
- dense log-mel autoencoder ([results](#autoencoder-results), [comparison with the DCASE baseline](docs/autoencoder_baseline.md));
- frozen PANNs CNN14 embeddings with kNN ([results](#pannsknn-results));
- a side-by-side comparison with figures ([comparison](#method-comparison)) and a command-line demonstration ([demo](#demonstration));
- error analysis by operating condition and memory, time and model size on one machine ([errors and cost](#errors-and-cost)).

The study is summarised on the [project poster](#poster). The full report is kept separately in Google Docs.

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

Scores increase with anomaly likelihood. The 95th percentile of source-normal calibration scores sets the threshold separately per machine, section and fitted model; decisions use `score > threshold`. The evaluator reports, for source, target and pooled test clips, two AUCs, the standardised pAUC at FPR 0.1, recall and FPR:

- `auc` compares the normal and anomalous clips of one domain only. The README tables below use it.
- `auc_dcase` follows the official [DCASE 2024 evaluator](https://github.com/nttcslab/dcase2024_task2_evaluator): the normal clips of one domain against the anomalous clips of both domains.

The two can differ a lot under domain shift. For example, with MFCC on fan, target `auc` is about 0.50 but `auc_dcase` is about 0.29, because target-normal fan clips score above source anomalies. DCASE's official pAUC uses pooled domains, so domain-specific pAUC here is additional analysis. The evaluator also prints a DCASE-style harmonic mean of source and target `auc_dcase` and pooled pAUC. These selected-subset metrics are not a challenge ranking.

Compare all methods that have results with `python scripts/compare_methods.py results`; see [Method comparison](#method-comparison).

## MFCC/Isolation Forest results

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

Run protocol tests with `python -m unittest discover -s tests -v`. See [the project protocol](docs/protocol.md) for references and interpretation.

## Autoencoder results

A dense autoencoder over 5 stacked 128-band log-mel frames (four 128-unit layers, 8-unit bottleneck) is trained on the fit clips. Each clip is scored by its mean squared reconstruction error. The architecture follows the [DCASE baseline](https://github.com/nttcslab/dcase2023_task2_baseline_ae), but this is a reimplementation trained for 10 epochs. With 10 target clips, every AUC is within 2.2 points of the published baseline value, but several settings differ, so these results are not a baseline reproduction. See [the differences and the comparison](docs/autoencoder_baseline.md).

```sh
python -m scripts.autoencoder.autoencoder data results/partitions/seed-11_target-0.csv results/ae/seed-11_target-0 --seed 11 --epochs 10
python -m acousticpulse.evaluate results/ae/seed-11_target-0/scores.csv results/ae/seed-11_target-0/metrics.csv
python scripts/summarize_metrics.py results/ae
```

Target-domain AUC, mean ± standard deviation over seeds 11, 22 and 33:

| Machine | 0 target clips | 1 | 5 | 10 |
|---|---|---|---|---|
| bearing | 0.645 ± 0.013 | 0.650 ± 0.011 | 0.642 ± 0.004 | 0.650 ± 0.006 |
| fan | 0.551 ± 0.014 | 0.625 ± 0.087 | 0.660 ± 0.008 | 0.645 ± 0.006 |
| gearbox | 0.704 ± 0.012 | 0.704 ± 0.003 | 0.711 ± 0.009 | 0.705 ± 0.006 |

- With the domain-restricted `auc`, the autoencoder exceeds MFCC/Isolation Forest on every machine in both domains (for example, source AUC 0.60–0.67 against 0.50–0.56). With `auc_dcase` it is higher in most cells, with two exceptions: gearbox target, where it is slightly below MFCC (0.670–0.676 against 0.673–0.685), and fan source with 10 target clips (0.689 against 0.738).
- On fan, target clips matter most. With the DCASE-definition AUC (target normal clips against anomalies from both domains), fan target AUC rises from 0.30 with 0 clips to 0.54 with 10, and target FPR falls from 0.84 to 0.23. Fan source `auc_dcase` falls from 0.79 to 0.69 over the same range, which is the source-domain cost of adapting. MFCC shows neither effect.
- Bearing and gearbox do not change with target clips. On gearbox, the source-calibrated threshold gives target FPR 0 but target recall of only 0.08–0.10.

On an Apple M5 laptop (16 GB, CPU only, Python 3.12), one partition (training and scoring for all three machines) takes 85–111 s once log-mel frames are cached. The frame cache is 2.7 GB.

## PANNs/kNN results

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

- PANNs/kNN exceeds MFCC/Isolation Forest on bearing and fan target AUC and falls below it on gearbox. On gearbox its source AUC is below chance (0.44–0.47; `auc_dcase` 0.48–0.52).
- Target clips help where the domain shift is largest: on fan, target AUC rises from 0.588 to 0.677 and target FPR falls from 0.61 to 0.05 as 0 to 10 target clips are added. Bearing, which shows no source/target shift in the embeddings, does not change.
- A 16 kHz CNN14, k = 5, separate source/target search, embedding standardisation and frame-level scoring were also tested; none has a higher target AUC on every machine at every target count. The 16 kHz network comes closest: with 10 target clips it is higher on all three machines (by 0.005 to 0.013), but with 0 to 5 clips it is lower on fan. The main configuration was fixed before testing and was not changed. Settings and results are in [the PANNs experiment log](docs/panns_experiments.md).

Embedding all 3600 clips is done once and cached; each partition then only runs the kNN search. On a Windows laptop CPU (Python 3.12) embedding took about 35 minutes; on the Apple M5 laptop used for the other methods (16 GB, CPU only), embedding and all 12 partitions together took 214 s. The re-run on the M5 reproduces the domain-restricted AUC table above exactly. The checkpoint is 312 MB (Zenodo MD5 `541141fa2ee191a88f24a3219fff024e`).

These results cover the frozen PANNs detector only and are not a challenge ranking. With 10 target clips every seed uses the same target recordings, so fan has no spread across seeds.

## Method comparison

`scripts/compare_methods.py` prints every metric side by side, and `scripts/plot_results.py` draws the figures below from the same metrics files. Methods without results are skipped.

```sh
python scripts/compare_methods.py results
python scripts/plot_results.py results docs/figures
```

![Source and target AUC (DCASE definition) against the number of target clips](docs/figures/auc_dcase_vs_target_clips.png)

![Target FPR and recall at the source-calibrated threshold](docs/figures/target_fpr_recall.png)

DCASE-style harmonic mean of source and target `auc_dcase` and pooled pAUC over the three machines, mean ± standard deviation over seeds ([figure](docs/figures/harmonic_mean.png)):

| Method | 0 target clips | 1 | 5 | 10 |
|---|---|---|---|---|
| MFCC/IF | 0.512 ± 0.002 | 0.515 ± 0.001 | 0.513 ± 0.017 | 0.514 ± 0.016 |
| Autoencoder | 0.549 ± 0.007 | 0.575 ± 0.015 | 0.599 ± 0.005 | 0.608 ± 0.003 |
| PANNs/kNN | 0.531 ± 0.002 | 0.540 ± 0.001 | 0.555 ± 0.002 | 0.574 ± 0.002 |

- With the DCASE definition, target AUC changes with target clips only on fan, and only for the autoencoder (0.30 → 0.54) and PANNs/kNN (0.33 → 0.54). MFCC/IF stays near 0.29 on fan target because target-normal fan clips score above source anomalies.
- Both fan gains cost source AUC: 0.79 → 0.69 for the autoencoder and 0.75 → 0.65 for PANNs/kNN. Their harmonic-mean gains come from the target domain.
- No method wins everywhere. PANNs/kNN is best on bearing target (0.67), the autoencoder and MFCC/IF on gearbox target (0.67–0.69), where PANNs/kNN is lowest (0.58–0.59). The autoencoder has the highest harmonic mean at every target count.
- The source-calibrated threshold does not control target false alarms. Fan target FPR with 0 target clips is 0.57–0.84; with 10 clips it falls to 0.23 for the autoencoder and 0.05 for PANNs/kNN but stays at 0.57 for MFCC/IF. On gearbox, MFCC/IF and the autoencoder give target FPR 0 with recall of 0.10 or less.

## Errors and cost

[Error analysis and computational cost](docs/error_analysis.md) breaks false alarms and missed anomalies down by operating condition. With 10 target clips:

- 189 of the 300 anomalous test clips are missed by all three methods in every seed.
- On bearing, most detected anomalies are recorded at velocity 16. On fan, most target false alarms come from condition `n_X`.

| Method | Peak memory, inference | Time per clip | Model size | Peak memory, fit |
|---|---|---|---|---|
| MFCC/IF | 257 MB | 2.9 ms | 0.9 MB | 261 MB |
| Autoencoder | 411 MB | 5.9 ms | 1.1 MB | 2,944 MB |
| PANNs/kNN | 1,184 MB | 50 ms | 335 MB | 1,144 MB (cached embeddings) |

```sh
python scripts/error_analysis.py results docs/error_analysis
python scripts/measure_cost.py data results docs/error_analysis/cost.csv
```

## Demonstration

`acousticpulse.demo` scores WAV files with a fitted MFCC/Isolation Forest run and prints the score, the calibration threshold for that machine and section, and the decision. It reproduces the scores in the run's `scores.csv`.

```sh
python -m acousticpulse.demo results/mfcc/seed-11_target-10 data/fan/test/section_00_target_test_normal_000*.wav
```

The machine is read from the path (`data/<machine>/<split>/`) and the section from the filename; pass `--machine` and `--section` for files stored elsewhere. Only the MFCC run keeps its fitted models; the autoencoder and PANNs scripts write scores only.

## Poster

[Poster as PDF](docs/poster/acousticpulse_poster.pdf)

[![AcousticPulse project poster](docs/poster/acousticpulse_poster.png)](docs/poster/acousticpulse_poster.pdf)
