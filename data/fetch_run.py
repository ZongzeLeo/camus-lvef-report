"""Fetch and verify the frozen artifacts from Sayeh's final, public training run."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

BASE = ("https://raw.githubusercontent.com/ZongzeLeo/523_Group_project/"
        "4da750c96718d1566a81ebdea4433e7a2bfd1f2b/sayeh_training/runs/unet_e80/")
CHECKSUMS = {
    "unet_e80_masks.tar.gz": "5312b389f8938e11807f94e0fe4e1d15b41ab8f19d8078cd10531c8f0f312439",
    "best.pt": "400b82eea8deec4f4d0ff719fc46300b79104262e15a591c7f94b53eb2983daf",
}


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def fetch(name, output):
    destination = output / name
    if destination.exists():
        if digest(destination) != CHECKSUMS[name]:
            raise ValueError(f"Existing {destination} differs from the pinned artifact")
        return destination
    with TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp) / name
        with urlopen(BASE + name, timeout=90) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if digest(path) != CHECKSUMS[name]:
            raise ValueError(f"Checksum mismatch for {name}")
        path.replace(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/unet_e80"))
    parser.add_argument("--checkpoint", action="store_true", help="Also fetch best.pt for inference")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = fetch("unet_e80_masks.tar.gz", args.output)
    predictions = args.output / "predictions"
    if not predictions.exists():
        with TemporaryDirectory(dir=args.output) as tmp:
            with tarfile.open(archive, "r:gz") as src:
                src.extractall(tmp, filter="data")
            (Path(tmp) / "predictions").rename(predictions)
    if args.checkpoint:
        fetch("best.pt", args.output)
    print(f"Frozen predictions: {predictions}")


if __name__ == "__main__":
    main()
