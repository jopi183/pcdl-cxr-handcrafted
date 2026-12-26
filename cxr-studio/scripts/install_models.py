"""Install optional packs from a local directory or an HTTPS release."""

from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen
from shutil import copyfileobj
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.storage import HASH, MODELS, verify, restore

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Directory or HTTPS release asset base URL")
    parser.add_argument("models", nargs="*", default=["SVM", "KNN"])
    args = parser.parse_args()
    for k in args.models:
        if k not in ("SVM", "KNN"):
            parser.error("Use SVM or KNN")
        name = k + ".pack"
        with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
            target = Path(tmp) / name
            if args.source.startswith("https://"):
                source = urlopen(args.source.rstrip("/") + "/" + name, timeout=120)
            else:
                source = (Path(args.source) / name).open("rb")
            with source, target.open("wb") as out:
                copyfileobj(source, out)
            verify(target, HASH[name])
            target.replace(MODELS / name)
        print("Verified", restore(k))
