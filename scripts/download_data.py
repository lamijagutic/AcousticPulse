"""Download and extract the DCASE 2024 Task 2 development subsets used by AcousticPulse.

Usage: python scripts/download_data.py [data_dir] [--machines fan bearing gearbox] [--keep-zips]

Each archive is verified against the MD5 checksum published on Zenodo record
10902294 before extraction. The result is data/<machine>/{train,test}/*.wav.
"""
import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

RECORD = "https://zenodo.org/api/records/10902294/files"
CHECKSUMS = {
    "fan": "636a17ea9a130683f3a413724b8f5493",
    "bearing": "b4b750604c096d50586520a2fe6359a7",
    "gearbox": "cf146c49d78ced7532206ca0a83a1444",
}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url) as response, dest.open("wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()


def safe_extract(archive: Path, dest: Path) -> None:
    root = dest.resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if not (root / member).resolve().is_relative_to(root):
                raise ValueError(f"Unsafe path in archive: {member}")
        z.extractall(root)


def find_machine_dir(root: Path, machine: str) -> Path:
    for candidate in [root / machine, *root.rglob(machine)]:
        if (candidate / "train").is_dir() and (candidate / "test").is_dir():
            return candidate
    raise ValueError(f"No {machine}/train and {machine}/test directories in archive")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("data", type=Path, nargs="?", default=Path("data"))
    p.add_argument("--machines", nargs="+", choices=sorted(CHECKSUMS), default=list(CHECKSUMS))
    p.add_argument("--keep-zips", action="store_true", help="keep verified archives in data/_archives")
    args = p.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    archives = args.data / "_archives"

    for machine in args.machines:
        target = args.data / machine
        if (target / "train").is_dir() and (target / "test").is_dir():
            print(f"{machine}: already present, skipping")
            continue
        name = f"dev_{machine}.zip"
        cached = archives / name
        with tempfile.TemporaryDirectory(dir=args.data) as tmp:
            tmp = Path(tmp)
            zip_path = cached if cached.exists() else tmp / name
            if not cached.exists():
                print(f"{machine}: downloading {name}")
                download(f"{RECORD}/{name}/content", zip_path)
            if md5(zip_path) != CHECKSUMS[machine]:
                raise SystemExit(f"{machine}: checksum mismatch for {name}; delete it and retry")
            print(f"{machine}: checksum OK, extracting")
            safe_extract(zip_path, tmp / "x")
            shutil.move(str(find_machine_dir(tmp / "x", machine)), target)
            if args.keep_zips and not cached.exists():
                archives.mkdir(exist_ok=True)
                shutil.move(str(zip_path), cached)
        wavs = sum(1 for _ in target.rglob("*.wav"))
        print(f"{machine}: {wavs} WAV files in {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
