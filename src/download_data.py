"""Download the two public datasets and verify their SHA-256 checksums.

BPI Challenge 2017 (4TU.ResearchData, CC BY 4.0): https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b
SAPA 'bfi' survey items (psych R package, via the Rdatasets mirror on GitHub).
"""
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FILES = {
    "BPI_Challenge_2017.xes.gz": (
        "https://data.4tu.nl/file/34c3f44b-3101-4ea9-8281-e38905c68b8d/f3aec4f7-d52c-4217-82f4-57d719a8298c",
        "183c5e5189282779c811c78c33ff936351b3dd201165d612211fc220936f8249"),
    "bfi.csv": (
        "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/psych/bfi.csv",
        "68ae71a96c2157b0c49b8d8f8ccaee1292f5e92adce9a3f202fdc7efac883dc9"),
}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in FILES.items():
        path = RAW / name
        if not path.exists():
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(url, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sha:
            raise SystemExit(f"{name}: checksum mismatch ({digest})")
        print(f"{name}: OK")


if __name__ == "__main__":
    main()
