"""Restore a byte-for-byte copy of each optional large model before loading."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
HASH = json.loads((MODELS / "checksums.json").read_text())
CHUNK = 4 * 1024 * 1024


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(
                f"Checksum failed for {path.name}. Restore the original file."
            )


def available(key):
    return any((MODELS / (key + ext)).is_file() for ext in (".joblib", ".pack"))


def restore(key):
    path = MODELS / (key + ".joblib")
    if path.exists():
        verify(path, HASH[path.name])
        return path
    pack = path.with_suffix(".pack")
    verify(pack, HASH[pack.name])
    # The archive separates byte lanes within each block for lossless compression.
    width = 8 if key == "SVM" else 4
    with tempfile.NamedTemporaryFile(dir=MODELS, delete=False) as tmp:
        dest = Path(tmp.name)
    try:
        with gzip.open(pack, "rb") as source, dest.open("wb") as out:
            while data := source.read(CHUNK):
                n = len(data)
                decoded = bytearray(n)
                for i in range(width):
                    decoded[i::width] = data[
                        i * (n // width) + min(i, n % width) : (i + 1) * (n // width)
                        + min(i + 1, n % width)
                    ]
                out.write(decoded)
        verify(dest, HASH[path.name])
        os.replace(dest, path)
    finally:
        dest.unlink(missing_ok=True)
    return path
