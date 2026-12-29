"""Restore missing BGE files and reference index, or replay development routing."""

import argparse
import json
import os
import shutil
import sys
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4


def prepare():
    import numpy as np
    import pandas as pd

    from customer_support.routing import adv, cal, normalize_input, settings

    _, _, gate = settings()
    meta = gate["index"]
    adv.BGE.mkdir(exist_ok=True, parents=True)

    def ensure(path, digest, build):
        if not path.exists():
            tmp = path.with_name(uuid4().hex + path.suffix)
            try:
                build(tmp)
                if cal.sha(tmp) != digest:
                    raise ValueError(f"Reconstruction mismatch for {path.name}")
                os.link(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        if cal.sha(path) != digest:
            raise ValueError(f"Unexpected fingerprint for {path.name}")

    def download(tmp):
        remote = "onnx/model.onnx" if tmp.suffix == ".onnx" else "tokenizer.json"
        url = f"https://huggingface.co/{gate['model']}/resolve/{meta['revision']}/{remote}"
        with urlopen(url, timeout=120) as source, tmp.open("xb") as target:
            shutil.copyfileobj(source, target)

    def build_index(tmp):
        path = cal.DATA.parent / "transformer_train.parquet"
        if cal.sha(path) != meta["data"]:
            raise ValueError("Reference data mismatch")
        texts = (
            pd.read_parquet(path, columns=["text"]).text.map(normalize_input).tolist()
        )
        if sha256(json.dumps(texts).encode()).hexdigest() != meta["normalized_sha256"]:
            raise ValueError("Reference order or preprocessing mismatch")
        encode = adv.encoder()
        np.save(
            tmp,
            np.vstack([encode(texts[i : i + 16]) for i in range(0, len(texts), 16)]),
        )

    for file, digest in meta["files"].items():
        ensure(adv.BGE / file, digest, download)
    ensure(adv.OUT / "index.npy", meta["sha256"], build_index)
    record = adv.OUT / "index.json"
    if not record.exists():
        with record.open("x") as f:
            json.dump(meta, f, indent=2)
    if cal.read(record) != meta:
        raise ValueError("Index provenance mismatch")
    print("Verified BGE package and reference index")


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify"])
    if parser.parse_args().action == "prepare":
        prepare()
    else:
        from customer_support.routing import verify

        verify()
