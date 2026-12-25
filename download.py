"""Download NASA's C-MAPSS turbofan data (12 MB) into data/."""

import argparse
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
FILES = [f"{kind}_{subset}.txt" for subset in SUBSETS for kind in ("train", "test", "RUL")]


def extract(archive: bytes, folder: Path) -> None:
    """Write only the twelve data files from the zip into the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        by_name = {Path(name).name: name for name in zipped.namelist()}
        missing = [name for name in FILES if name not in by_name]
        if missing:
            raise ValueError(f"The archive has no {', '.join(missing)}")
        for name in FILES:
            (folder / name).write_bytes(zipped.read(by_name[name]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data"))
    folder = parser.parse_args().folder
    if all((folder / name).exists() for name in FILES):
        print(f"All {len(FILES)} files are already in {folder}")
        return
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != SHA256:
        raise SystemExit("NASA's file is not the one this project was built with. Nothing written.")
    extract(archive, folder)
    print(f"Wrote {len(FILES)} files to {folder}")


if __name__ == "__main__":
    main()
