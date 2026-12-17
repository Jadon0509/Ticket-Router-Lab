"""Fetch only pinned input files. Check the local cache on every run."""
import hashlib
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/"
DIGESTS = {
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
}


def dataset(root=Path("data")):
    root.mkdir(exist_ok=True)
    for name, expected in DIGESTS.items():
        path = root / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urllib.request.urlopen(BASE + name, timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}. Remove {path} to download again.")
        if not path.exists():
            path.write_bytes(data)
    return root
