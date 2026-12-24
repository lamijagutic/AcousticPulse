# Autoencoder and the DCASE baseline

Our autoencoder (`scripts/autoencoder/autoencoder.py`) reimplements the architecture of the [DCASE baseline](https://github.com/nttcslab/dcase2023_task2_baseline_ae). This page lists where it departs from the baseline code at commit [`f44242e`](https://github.com/nttcslab/dcase2023_task2_baseline_ae/tree/f44242ec1f78f6cc34f53f43fb88be1ce5d13d47) and compares the results with the published values. It is not a baseline reproduction.

## Settings

The same in both: 128-band log-mel spectrograms (n_fft 1024, hop 512), 5 stacked frames (640 inputs), four 128-unit hidden layers in the encoder and in the decoder, an 8-unit bottleneck, Adam with learning rate 0.001 and batch size 256. The [baseline paper](https://arxiv.org/abs/2303.00455) describes three hidden layers; the code has four.

| Setting | DCASE baseline | Our autoencoder |
|---|---|---|
| Epochs | 100 | 10 |
| Input scaling | log-mel used directly | standardised with the fit-set mean and standard deviation |
| Bottleneck | linear, batch normalisation, ReLU | linear, ReLU |
| Batch normalisation | momentum 0.01, ε 0.001 | PyTorch defaults (momentum 0.1, ε 0.00001) |
| Held-out training data | 10% of the training windows, as a random validation split | 10% of source-normal clips (99 per machine), for threshold calibration |
| Decision threshold | 90th percentile of a gamma distribution fitted to training and validation batch losses | 95th percentile of calibration scores |
| Score | MSE or selective Mahalanobis | MSE only |

The threshold does not affect AUC or pAUC.

## Results

Our values use 10 target clips and are the mean ± standard deviation over seeds 11, 22 and 33, with `auc_dcase` for the domain AUC and pooled pAUC at FPR 0.1. The DCASE values are the MSE results on the development set from the [task page](https://dcase.community/challenge2024/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring), also over three seeds. The difference is ours minus DCASE in percentage points, computed before rounding.

| Machine | Metric | Ours | DCASE | Difference |
|---|---|---|---|---|
| bearing | source AUC | 0.622 ± 0.004 | 0.620 ± 0.006 | +0.2 |
| bearing | target AUC | 0.634 ± 0.004 | 0.614 ± 0.003 | +2.0 |
| bearing | pAUC | 0.570 ± 0.004 | 0.576 ± 0.003 | −0.6 |
| fan | source AUC | 0.689 ± 0.003 | 0.677 ± 0.007 | +1.1 |
| fan | target AUC | 0.536 ± 0.006 | 0.552 ± 0.009 | −1.7 |
| fan | pAUC | 0.560 ± 0.006 | 0.575 ± 0.002 | −1.5 |
| gearbox | source AUC | 0.689 ± 0.004 | 0.704 ± 0.006 | −1.5 |
| gearbox | target AUC | 0.672 ± 0.005 | 0.693 ± 0.008 | −2.2 |
| gearbox | pAUC | 0.552 ± 0.002 | 0.557 ± 0.004 | −0.5 |

- Every AUC is within 2.2 points of the published value and every pAUC within 1.5 points. pAUC is lower on all three machines.
- The harmonic mean over these nine values is 0.608 ± 0.003 for ours and 0.614 when computed from the published averages.
- Several settings differ at once, so the differences cannot be attributed to any one of them.

To get our values, run all 12 partitions as described in the [README](../README.md#autoencoder-results), then `python scripts/compare_methods.py results`.
