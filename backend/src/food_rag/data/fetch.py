"""Fetch pinned, checksum-verified sources to ignored local directories."""
from pathlib import Path
import hashlib
import urllib.request

ROOT = Path(__file__).resolve().parents[4]
SOURCES = [
    ('data/raw/pythainlp/train.parquet', 'https://huggingface.co/datasets/pythainlp/thai_food_v1.0/resolve/1787e78555f8faf2980b1db237450ceda37a8356/data/train-00000-of-00001-e8b362f32bb3715c.parquet', 'a626afdc1742070ea63c767cec50a8941c165d0fc99c1fcae4be310a92656836'),
    ('data/quarantine/chokf/source.csv', 'https://huggingface.co/datasets/ChokF/thai_food/resolve/c614eb6fbf031d4a68575a753f90420d564f2fee/thai_food_dataset.csv', 'cdc296ed9107f6ad795a2150434e50d44a9b5c773bdd15571100cec90dabd3e6'),
]


def main():
    for relative, url, expected in SOURCES:
        target = ROOT / relative
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise SystemExit(f'Existing file has wrong checksum: {target}')
            print(f'checked {relative}')
            continue
        data = urllib.request.urlopen(url, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f'Unexpected checksum for {url}')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(0o444)
        print(f'downloaded {relative}')


if __name__ == '__main__':
    main()
