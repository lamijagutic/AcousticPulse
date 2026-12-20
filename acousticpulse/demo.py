"""Score WAV files with a fitted MFCC/Isolation Forest run and print the decision.

The run folder is one written by acousticpulse.classical: it holds a fitted
model per machine and section (<machine>-<section>.joblib) and scores.csv with
the calibration rows. The threshold is the same 95th percentile of
source-normal calibration scores that acousticpulse.evaluate uses.

The machine is taken from the path (data/<machine>/<split>/<file>.wav) and the
section from the filename (section_00_...) unless given explicitly.

Usage:
  python -m acousticpulse.demo results/mfcc/seed-11_target-10 data/fan/test/section_00_target_test_anomaly_0001_*.wav
"""
import argparse
import csv
import re
from pathlib import Path

import joblib
import numpy as np

from acousticpulse.classical import features

SECTION = re.compile(r'section_(\d+)_')


def threshold(run: Path, machine: str, section: str, quantile: float = 0.95) -> float:
    with (run / 'scores.csv').open(newline='') as f:
        calibration = [float(r['score']) for r in csv.DictReader(f)
                       if r['role'] == 'calibration' and r['machine'] == machine and r['section'] == section]
    if not calibration:
        raise ValueError(f'No calibration scores for {machine}/{section} in {run}')
    return float(np.quantile(calibration, quantile))


def identify(wav: Path, machine: str | None, section: str | None) -> tuple[str, str]:
    if section is None:
        match = SECTION.match(wav.name)
        if not match:
            raise ValueError(f'Cannot read the section from {wav.name}; pass --section')
        section = match.group(1)
    return machine or wav.parent.parent.name, section


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', type=Path, help='folder written by acousticpulse.classical')
    p.add_argument('wavs', type=Path, nargs='+')
    p.add_argument('--machine')
    p.add_argument('--section')
    args = p.parse_args()
    models, thresholds = {}, {}
    print(f'{"file":<60} {"machine":<8} {"score":>8} {"threshold":>9}  decision')
    for wav in args.wavs:
        key = identify(wav, args.machine, args.section)
        if key not in models:
            models[key] = joblib.load(args.run / f'{key[0]}-{key[1]}.joblib')
            thresholds[key] = threshold(args.run, *key)
        score = float(-models[key].score_samples(features(wav).reshape(1, -1))[0])
        decision = 'ANOMALY' if score > thresholds[key] else 'normal'
        print(f'{wav.name[:60]:<60} {key[0]:<8} {score:>8.4f} {thresholds[key]:>9.4f}  {decision}')


if __name__ == '__main__':
    main()
