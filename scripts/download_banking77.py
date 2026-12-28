"""Fetch the original pinned BANKING77 Parquet bytes without re-encoding."""

import hashlib
from urllib.request import urlopen
from uuid import uuid4

from customer_support.data.loader import RAW_DATA_DIR, banking77_config


def main():
    cfg = banking77_config()
    folder = RAW_DATA_DIR / "banking77"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {"labels.txt": cfg["labels"], "revision.txt": [cfg["revision"]]}
    pending = {}
    for name, digest in cfg["sha256"].items():
        target = folder / name
        if target.exists():
            content = target.read_bytes()
        elif name in metadata:
            content = ("\n".join(metadata[name]) + "\n").encode()
        else:
            url = (
                f"{cfg['source']}/resolve/{cfg['revision']}/{cfg['source_files'][name]}"
            )
            with urlopen(url, timeout=60) as response:
                content = response.read()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}. No files replaced.")
        if not target.exists():
            pending[name] = content
        print(name, len(content), digest)
    for name, content in pending.items():
        staged = folder / f".{uuid4().hex}.tmp"
        try:
            with staged.open("xb") as stream:
                stream.write(content)
            (folder / name).hardlink_to(staged)
        finally:
            staged.unlink(missing_ok=True)
    print("New files:", len(pending))


if __name__ == "__main__":
    main()
