"""Build deterministic, recording-level partitions from DCASE development audio."""
import argparse
import csv
import hashlib
import random
import re
from collections import defaultdict
from pathlib import Path

PATTERN = re.compile(r"^section_(\d+)_(source|target)_(train|test)_(normal|anomaly)_", re.I)
MACHINES = ("fan", "bearing", "gearbox")
FIELDS = ("path", "machine", "section", "domain", "split", "label", "sha256")


def verify_recordings(root, rows):
    """Reject files that no longer match the partition's recorded contents."""
    for row in rows:
        path = Path(root) / row['path']
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row['sha256']:
            raise ValueError(f"Recording hash mismatch: {path}")


def manifest(root):
    root = Path(root).resolve()
    rows = []
    for machine in MACHINES:
        directory = root / machine
        if not directory.is_dir():
            raise ValueError(f"Missing machine directory: {directory}")
        paths = sorted(directory.rglob("*.wav"))
        if not paths:
            raise ValueError(f"No WAV recordings found for {machine}: {directory}")
        for path in paths:
            match = PATTERN.match(path.name)
            if not match:
                raise ValueError(f"Unexpected filename: {path}")
            section, domain, split, label = match.groups()
            domain, split, label = domain.lower(), split.lower(), label.lower()
            if path.parent.name != split:
                raise ValueError(f"Filename and directory split disagree: {path}")
            if split == "train" and label != "normal":
                raise ValueError(f"Non-normal training audio: {path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(dict(path=path.relative_to(root).as_posix(), machine=machine,
                             section=section, domain=domain, split=split, label=label, sha256=digest))
    if not rows:
        raise ValueError("No WAV recordings found")
    seen = {}
    for row in rows:
        if row['sha256'] in seen:
            raise ValueError(f"Duplicate audio content: {seen[row['sha256']]} and {row['path']}")
        seen[row['sha256']] = row['path']
    return rows


def partitions(rows, seed, target_count, calibration_fraction=0.1):
    if target_count not in (0, 1, 5, 10):
        raise ValueError("Target count must be 0, 1, 5 or 10")
    groups = defaultdict(list)
    for row in rows:
        groups[(row['machine'], row['section'])].append(row)
    result = []
    for key, group in sorted(groups.items()):
        source = sorted((r for r in group if r['split'] == 'train' and r['domain'] == 'source'), key=lambda r: r['path'])
        target = sorted((r for r in group if r['split'] == 'train' and r['domain'] == 'target'), key=lambda r: r['path'])
        if len(source) < 2 or len(target) < target_count or not any(r['split'] == 'test' for r in group):
            raise ValueError(f"Insufficient data for {key}: source={len(source)}, target={len(target)}")
        # Separate streams make target samples nested and independent of source partition size.
        salt = int.from_bytes(hashlib.sha256('/'.join(key).encode()).digest()[:8], 'big')
        random.Random(seed ^ salt).shuffle(source)
        random.Random(seed ^ salt ^ 0xAC0571C).shuffle(target)
        ncal = max(1, min(len(source)-1, round(len(source)*calibration_fraction)))
        for row in group:
            role = 'excluded'
            if row in source[:ncal]: role = 'calibration'
            elif row in source[ncal:] or row in target[:target_count]: role = 'fit'
            elif row['split'] == 'test': role = 'test'
            result.append({**row, 'role': role})
    return result


def write_csv(path, rows, fields):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path, help='directory containing fan, bearing and gearbox')
    p.add_argument('output', type=Path)
    p.add_argument('--seeds', type=int, nargs='+', default=[11, 22, 33])
    args = p.parse_args()
    rows = manifest(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'manifest.csv', rows, FIELDS)
    for seed in args.seeds:
        for count in (0, 1, 5, 10):
            write_csv(args.output / f'seed-{seed}_target-{count}.csv', partitions(rows, seed, count), (*FIELDS, 'role'))
    print(f"Wrote {len(rows)} recordings and {len(args.seeds)*4} partitions to {args.output}")

if __name__ == '__main__':
    main()
