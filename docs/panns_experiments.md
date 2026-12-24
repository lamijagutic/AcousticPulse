# PANNs/kNN experiment log

Owner: Fatima. Each entry records the code change, the command, and the observed results. Result files stay local under `results/panns/` and `scripts/eda/eda_outputs/`.

## Summary

**Goal.** The protocol assigns a frozen PANNs embedding / kNN detector: a pretrained audio network that is not trained on our data, compared with MFCC/Isolation Forest and the DCASE autoencoder on the same partitions. The study question is whether 1, 5 or 10 target-domain normal clips help under domain shift.

**Approach.** Each clip is turned into a CNN14 embedding, and its anomaly score is the cosine distance to the nearest fit clip (k = 1). The embedding analysis on the training split (E1.2) showed a strong source/target shift for fan, none for bearing and little for gearbox, which predicted where target clips would matter.

**Experiments.** E1 is the baseline. E2–E5 each change one part of it.

| Experiment | Change from E1 |
|---|---|
| E1 | CNN14 32 kHz, k = 1, cosine |
| E2 | CNN14 trained on 16 kHz audio, so recordings are not resampled |
| E3 | k = 5, pooled and with source and target searched separately |
| E4 | embeddings standardised with fit-clip statistics |
| E5 | one embedding per frame, clip scored by its most distant frame |

Target-domain AUC, mean over seeds 11, 22 and 33, with 0 → 10 target clips:

| Method | Bearing | Fan | Gearbox |
|---|---|---|---|
| MFCC/Isolation Forest (README) | 0.597 → 0.594 | 0.501 → 0.510 | 0.688 → 0.684 |
| E1 PANNs 32 kHz | 0.681 → 0.680 | 0.588 → 0.677 | 0.638 → 0.649 |
| E2 PANNs 16 kHz | 0.691 → 0.693 | 0.536 → 0.682 | 0.643 → 0.657 |
| E3 32 kHz, k = 5 pooled | 0.693 → 0.694 | 0.568 → 0.593 | 0.649 → 0.659 |
| E3 32 kHz, k = 5 domain-wise | 0.693 → 0.693 | 0.568 → 0.574 | 0.649 → 0.649 |
| E4 32 kHz, standardised | 0.603 → 0.605 | 0.352 → 0.549 | 0.551 → 0.565 |
| E5 32 kHz, frames (seed 11, 0 clips only) | 0.442 | 0.532 | 0.522 |

**Findings.**
- PANNs/kNN beats MFCC on bearing and fan in the target domain but not on gearbox.
- Target clips help where the domain shift is large: fan target AUC rises from 0.588 to 0.677 and target FPR falls from 0.61 to 0.05, while MFCC does not improve.
- The 16 kHz network helps bearing and gearbox slightly and fan only with 10 target clips.
- k = 5 lowers target AUC on fan, because averaging over several neighbours dilutes the few target clips, and raises it by about 0.01 on bearing and gearbox. Standardisation and frame-level scoring (one partition only) lower it on every machine: source-dominated statistics amplify the shift, and every clip contains some unusual frame.
- k = 1 on whole-clip 32 kHz embeddings, fixed before testing, remains the main configuration. No variant is better on every machine at every target count; with 10 target clips, the 16 kHz network is slightly better on all three (by 0.005 to 0.013).

**Next steps.** Domain-wise normalisation of the kNN distances, as used by training-free systems in recent DCASE challenges, is the one remaining change with support in the literature. The final comparison with the autoencoder needs the same three seeds and the shared evaluator.

## E1.2 Embedding EDA (train split only)

Command: `python -m scripts.eda.analyze_panns_embeddings`
Setup: CNN14 32 kHz (`Cnn14_mAP=0.431.pth`, SHA256 `0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31`), CPU, Windows laptop, about 35 min for 3000 clips.

Cosine distance from each normal training clip to its nearest other source clip:

| Machine | Source median | Source p95 | Target median | Target p95 |
|---|---|---|---|---|
| fan | 0.008 | 0.046 | 0.076 | 0.117 |
| bearing | 0.023 | 0.050 | 0.021 | 0.030 |
| gearbox | 0.040 | 0.077 | 0.047 | 0.071 |

Fan target clips lie far from source clips (strong domain shift); bearing shows none and gearbox little. Only 10 target clips per machine, so target values are rough.

## E1.3 kNN detector, first run

Config: CNN14 32 kHz, k=1, cosine distance, partition `seed-11_target-0`.

```sh
python -m acousticpulse.panns_knn data results/partitions/seed-11_target-0.csv results/panns/seed-11_target-0
python -m acousticpulse.evaluate results/panns/seed-11_target-0/scores.csv results/panns/seed-11_target-0/metrics.csv
```

| Machine | Source AUC | Target AUC | Target recall | Target FPR |
|---|---|---|---|---|
| bearing | 0.582 | 0.690 | 0.30 | 0.02 |
| fan | 0.524 | 0.584 | 0.82 | 0.64 |
| gearbox | 0.440 | 0.644 | 0.10 | 0.04 |

Single seed; not yet comparable with the three-seed MFCC table. Fan target FPR 0.64 matches the domain shift seen in E1.2.

## E1.4 kNN detector, all partitions

Config: CNN14 32 kHz, k=1, cosine distance, seeds 11, 22 and 33 with 0, 1, 5 and 10 target clips.

```sh
python scripts/summarize_metrics.py results/panns
```

Target-domain AUC, mean ± standard deviation over seeds (MFCC/Isolation Forest from the README in brackets):

| Machine | 0 target clips | 1 | 5 | 10 |
|---|---|---|---|---|
| bearing | 0.681 ± 0.010 (0.597) | 0.681 ± 0.010 (0.596) | 0.681 ± 0.010 (0.583) | 0.680 ± 0.010 (0.594) |
| fan | 0.588 ± 0.003 (0.501) | 0.606 ± 0.028 (0.525) | 0.612 ± 0.032 (0.509) | 0.677 ± 0.000 (0.510) |
| gearbox | 0.638 ± 0.010 (0.688) | 0.641 ± 0.004 (0.700) | 0.642 ± 0.005 (0.695) | 0.649 ± 0.011 (0.684) |

- Fan improves with target clips: target AUC 0.588 to 0.677 and target FPR 0.61, 0.47, 0.32, 0.05. Target recall falls from 0.76 to 0.18 because the threshold is calibrated on source clips only.
- Bearing does not change with target clips; gearbox improves slightly. This matches the domain shift measured in E1.2.
- PANNs beats MFCC on bearing and fan target AUC but not on gearbox, where source AUC is 0.44–0.47 (below chance).
- With 10 target clips every seed uses the same 10 target recordings, so fan target AUC has zero spread across seeds.

## E2 CNN14 16 kHz network

Change: `acousticpulse/panns_knn_16k.py` uses the CNN14 network trained on 16 kHz audio (`Cnn14_16k_mAP=0.438.pth`, Zenodo 3987831, SHA256 `e2ee543a27919542c2ea03eabaa70b24dcd4e6c8e05621de6b67a94e4c5058e6`), so the 16 kHz recordings are not resampled. The kNN detector is unchanged (k=1, cosine). The checkpoint needs `weights_only=False` with PyTorch 2.6+, so the script checks its SHA256 before loading. Embedding 3600 clips took about 45 min on CPU.

```sh
python -m acousticpulse.panns_knn_16k data results/partitions/seed-11_target-0.csv results/panns_16k/seed-11_target-0
python scripts/summarize_metrics.py results/panns_16k
```

Target-domain AUC, mean ± standard deviation over seeds (E1 32 kHz in brackets):

| Machine | 0 target clips | 1 | 5 | 10 |
|---|---|---|---|---|
| bearing | 0.691 ± 0.004 (0.681) | 0.691 ± 0.004 (0.681) | 0.693 ± 0.005 (0.681) | 0.693 ± 0.005 (0.680) |
| fan | 0.536 ± 0.002 (0.588) | 0.567 ± 0.036 (0.606) | 0.598 ± 0.018 (0.612) | 0.682 ± 0.000 (0.677) |
| gearbox | 0.643 ± 0.005 (0.638) | 0.643 ± 0.004 (0.641) | 0.653 ± 0.001 (0.642) | 0.657 ± 0.005 (0.649) |

- Gearbox source AUC rises from 0.44–0.47 to 0.53–0.54, no longer below chance; bearing and gearbox target AUC improve slightly.
- Fan is worse with 0–5 target clips (target FPR 0.72 at 0 clips against 0.61 in E1) and equal at 10; fan target FPR falls faster with target clips (0.23 at 5 against 0.32).
- Neither network is better everywhere, so E3 is run with both and all results are reported.

## E3 Domain-wise kNN (plan, written before running)

With k = 1, searching source and target fit clips separately gives the same score as the pooled search, so the comparison needs k > 1. k = 5 was chosen before any E3 run as the middle of the target counts (1, 5, 10); it is not tuned, since anomalies exist only in the test split. Both networks are run with pooled and domain-wise k = 5 and all results are reported.

## E3 Domain-wise kNN, results

Pooled and domain-wise kNN with k = 5 on the E1 (32 kHz) and E2 (16 kHz) embeddings, all 12 partitions.

Fan target-domain AUC, mean over seeds (0, 1, 5, 10 target clips):

| Network | Variant | 0 | 1 | 5 | 10 |
|---|---|---|---|---|---|
| 32 kHz | k=1 (E1) | 0.588 | 0.606 | 0.612 | 0.677 |
| 32 kHz | k=5 pooled | 0.568 | 0.570 | 0.577 | 0.593 |
| 32 kHz | k=5 domain-wise | 0.568 | 0.603 | 0.569 | 0.574 |
| 16 kHz | k=1 (E2) | 0.536 | 0.567 | 0.598 | 0.682 |
| 16 kHz | k=5 pooled | 0.555 | 0.556 | 0.575 | 0.617 |
| 16 kHz | k=5 domain-wise | 0.555 | 0.569 | 0.579 | 0.614 |

- k = 5 weakens the benefit of target clips on fan: with 10 target clips, 32 kHz target FPR is 0.23 (pooled) and 0.25 (domain-wise) against 0.05 with k = 1.
- Domain-wise search helps with one target clip (32 kHz fan target FPR 0.37) but not with five, where the target branch averages over all five dissimilar target clips and the source branch wins (FPR 0.56, as with none).
- Bearing and gearbox change by about ±0.01–0.02 target AUC, with no consistent direction across networks.
- k = 1 remains the configuration fixed before testing; E3 shows the method is sensitive to k when target clips are few.

## E4 Standardised embeddings

Per-dimension standardisation of the cached embeddings with the mean and standard deviation of each partition's fit clips, then the E1/E2 kNN (k = 1, cosine). Both networks, all 12 partitions.

Target-domain AUC, mean over seeds, without → with standardisation (0 and 10 target clips):

| Machine | Network | 0 | 10 |
|---|---|---|---|
| bearing | 32 kHz | 0.681 → 0.603 | 0.680 → 0.605 |
| bearing | 16 kHz | 0.691 → 0.619 | 0.693 → 0.622 |
| fan | 32 kHz | 0.588 → 0.352 | 0.677 → 0.549 |
| fan | 16 kHz | 0.536 → 0.500 | 0.682 → 0.538 |
| gearbox | 32 kHz | 0.638 → 0.551 | 0.649 → 0.565 |
| gearbox | 16 kHz | 0.643 → 0.553 | 0.657 → 0.540 |

- Target AUC falls for every machine and network; 32 kHz fan drops below chance.
- Source AUC rises for fan 16 kHz (0.54 to 0.60) and gearbox (32 kHz 0.44–0.47 to 0.50–0.56, 16 kHz 0.53–0.54 to 0.56–0.59) and falls for bearing.
- The statistics come from fit clips that are almost all source, so dimensions that are nearly constant in the source domain are amplified and the domain shift grows. Raw embeddings with cosine distance remain the better choice for the target-count question.

## E5 Frame-level embeddings (plan, written before running)

CNN14 averages the whole 10 s clip into one embedding, so a short anomaly may be diluted. E5 keeps the about 31 frame embeddings per clip that CNN14 computes before pooling, matches each held-out frame to its nearest fit frame (k = 1, cosine) and scores the clip by its most distant frame. Fixed before running: 32 kHz network only (the E1 baseline), k = 1, max over frames.

## E5 Frame-level embeddings, results (one partition)

Run on `seed-11_target-0` only. Target-domain AUC against E1: bearing 0.442 (0.690), fan 0.532 (0.584), gearbox 0.522 (0.644). Scores cluster just below the threshold for normal and anomalous clips alike: every clip has some unusual frame, so the most distant frame does not separate them, while pooling over the clip in E1 averages this out. The remaining partitions were not run.
