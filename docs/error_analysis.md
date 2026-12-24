# Error analysis and computational cost

All rates are means over seeds 11, 22 and 33 at the source-calibrated threshold (95th percentile), the same decision rule as `acousticpulse.evaluate`. Operating conditions are read from the DCASE filenames. Full tables: [error_rates.csv](error_analysis/error_rates.csv), [persistent_errors.csv](error_analysis/persistent_errors.csv) and [cost.csv](error_analysis/cost.csv).

```sh
python scripts/error_analysis.py results docs/error_analysis
python scripts/measure_cost.py data results docs/error_analysis/cost.csv
```

## Fan: false alarms come mainly from condition n_X

Target domain, 0 → 10 target clips, 25 normal and 25 anomalous clips per condition:

| Condition | Method | FPR | Recall |
|---|---|---|---|
| n_X | MFCC/IF | 0.97 → 0.99 | 0.97 → 0.99 |
| n_X | Autoencoder | 1.00 → 0.40 | 1.00 → 0.53 |
| n_X | PANNs/kNN | 1.00 → 0.11 | 1.00 → 0.31 |
| n_Y | MFCC/IF | 0.16 → 0.15 | 0.19 → 0.19 |
| n_Y | Autoencoder | 0.68 → 0.05 | 0.77 → 0.32 |
| n_Y | PANNs/kNN | 0.21 → 0.00 | 0.52 → 0.05 |

- Without target clips every method flags almost every n_X clip, healthy or not. The high recall there is not detection.
- Target clips lower false alarms and recall together. The autoencoder's gap between recall and FPR on n_X grows from 0.00 to 0.13, and that of PANNs/kNN from 0.00 to 0.20.

## Bearing: faults are caught mainly at velocity 16

Recall with 10 target clips, and in brackets the AUC within the condition (12–13 normal and 12–13 anomalous clips each):

| Domain | Method | vel 4 | vel 8 | vel 12 | vel 16 |
|---|---|---|---|---|---|
| source | MFCC/IF | 0.03 (0.53) | 0.03 (0.50) | 0.00 (0.29) | 0.44 (0.76) |
| source | Autoencoder | 0.03 (0.63) | 0.06 (0.64) | 0.00 (0.35) | 0.77 (0.86) |
| source | PANNs/kNN | 0.00 (0.55) | 0.06 (0.54) | 0.08 (0.47) | 0.69 (0.82) |
| target | MFCC/IF | 0.00 (0.45) | 0.11 (0.90) | 0.00 (0.49) | 0.36 (0.61) |
| target | Autoencoder | 0.00 (0.48) | 0.06 (0.82) | 0.08 (0.47) | 0.87 (0.92) |
| target | PANNs/kNN | 0.00 (0.62) | 0.03 (0.56) | 0.14 (0.58) | 0.85 (0.97) |

Two kinds of missed anomaly appear:

- **Threshold.** At target velocity 8, MFCC/IF and the autoencoder rank anomalies well above normal clips (AUC 0.90 and 0.82) but recall is about 0.1 or less, because one threshold is shared by all velocities.
- **Representation.** At velocity 12, AUC is at or below about 0.6 for every method, so no threshold separates the clips well.

## Gearbox: missed anomalies

Gearbox filenames carry no attribute. In the target domain FPR is at most 0.04, but recall is 0.05–0.10, although AUC is 0.65–0.71. The source-calibrated threshold is too high for the target domain.

## Errors shared by all methods

Anomalous test clips missed by all three methods in all three seeds, with 10 target clips:

| Machine | Source | Target |
|---|---|---|
| bearing | 36 / 50 | 32 / 50 |
| fan | 36 / 50 | 7 / 50 |
| gearbox | 38 / 50 | 40 / 50 |

That is 189 of 300. No healthy clip is a false alarm for all three methods in every seed. Clips to listen to are listed in `persistent_errors.csv`, for example the `n_X` target-normal clips flagged by two methods.

## Computational cost

Apple M5 laptop, 16 GB, CPU only, Python 3.12. Each measurement runs in its own process, and peak resident memory includes Python and the imported libraries.

| Method | Peak memory, inference | Time per clip | Model size | Peak memory, fit | Fit time |
|---|---|---|---|---|---|
| MFCC/IF | 257 MB | 2.9 ms | 0.9 MB | 261 MB | 14 s |
| Autoencoder | 411 MB | 5.9 ms | 1.1 MB | 2,944 MB | 91 s |
| PANNs/kNN | 1,184 MB | 50 ms | 335 MB | 1,144 MB | 3 s |

- Inference loads one fan model and scores 50 clips one at a time, audio loading included, after one warm-up clip. Memory is the highest and time the median of three runs. Memory varied by 1 MB between runs. PANNs embeds all clips before the neighbour search, as in `acousticpulse.panns_knn`; alternating the two clip by clip made the embedding about three times slower on this laptop.
- Fit runs one partition (seed 11, 10 target clips, all three machines) once, including scoring. The autoencoder used cached log-mel frames. PANNs/kNN used cached embeddings, so its 3 s excludes the 214 s needed to embed all clips.
- The autoencoder script does not save weights, so its inference was measured with untrained weights of the same architecture. PANNs/kNN model size is the checkpoint (327 MB, or 312 MiB) plus the reference embeddings of one machine.

## Limits

The conditions were examined after the test results were known, so this section is descriptive and was not used to choose settings. Each bearing condition has only 12–13 clips per class and domain, so one clip changes a rate by about 0.08. The fan attribute `n` is a noise index: the [DCASE task description](https://dcase.community/challenge2024/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) says the fan domains differ in the machine sounds mixed into the recording. It does not describe the individual noises X and Y.
