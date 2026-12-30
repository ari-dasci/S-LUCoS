"""Install the public TabClustPFN checkpoint after verifying the file digest."""

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "checkpoints" / "TabClustPFN" / "step-10000.ckpt"
URL = "https://drive.usercontent.google.com/download?id=1GzZBgVXwOB8y9JM89xa7ln-la6v2sUO3&export=download&confirm=t"
EXPECTED = "feb7ab7ad21cd4702b57ce92338ace65f0d852ef1bc00653f2d7049a235095a2"


def verify(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == EXPECTED


def main():
    if DESTINATION.exists():
        if not verify(DESTINATION):
            raise ValueError(f"Existing checkpoint has a different SHA-256: {DESTINATION}")
    else:
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DESTINATION.parent) as temp:
            path = Path(temp) / DESTINATION.name
            with urlopen(URL, timeout=120) as response, path.open("wb") as target:
                shutil.copyfileobj(response, target)
            if not verify(path):
                raise ValueError("The encoder download does not match the reference SHA-256")
            path.replace(DESTINATION)
    print(DESTINATION)


if __name__ == "__main__":
    main()
