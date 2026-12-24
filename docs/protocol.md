# Experiment protocol and remaining work

Owners: Lamija — data, MFCC and evaluation; Dženeta — DCASE autoencoder; Fatima — PANNs and kNN. All members review the protocol, analysis and deliverables.

For each machine and section, fit using only source-normal training recordings and the selected target-normal recordings. Calibration uses held-out source-normal recordings. Test audio is excluded from fitting, calibration and configuration selection. Each recording is assigned as a unit. Report target and source AUC separately; official-style pAUC pools domains. Report seed-level values, mean and variability, false alarms and missed anomalies, and tested hardware, processing time, model size and memory. The 95th percentile calibration threshold is fixed before test inspection and is not a guarantee of target-domain false-positive rate.

Status. All three detectors (MFCC/Isolation Forest, the dense log-mel autoencoder and the frozen [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) embedding/kNN detector) consume the same partitions, write the evaluator's score columns and have been run on all 12 partitions. The shared evaluator reports the domain AUC with the [DCASE evaluator](https://github.com/nttcslab/dcase2024_task2_evaluator)'s definition (`auc_dcase`) alongside the domain-restricted AUC. The command-line demonstration and the comparison figures are in the README; the error analysis by attribute and the cost measurement are in [error_analysis.md](error_analysis.md). The autoencoder's departures from the pinned [DCASE autoencoder](https://github.com/nttcslab/dcase2023_task2_baseline_ae) and the comparison with the published values are in [autoencoder_baseline.md](autoencoder_baseline.md).

Remaining:
- the report and poster.

The autoencoder is a reimplementation trained for 10 epochs. Do not present its results, or results from any other changed configuration, as a baseline reproduction.

References: [DCASE task specification and baseline results](https://dcase.community/challenge2024/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring); [dataset](https://zenodo.org/records/10902294); Harada et al., [First-shot anomaly sound detection for machine condition monitoring: A domain generalization baseline](https://arxiv.org/abs/2303.00455), 2023. The baseline addresses first-shot domain generalisation; it does not by itself answer the proposed target-count comparison. PANNs offers pretrained audio representations, but transfer to industrial sound is an empirical question. MFCC/Isolation Forest is a lightweight comparison rather than a reproduction of the DCASE baseline.
