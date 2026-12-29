"""Build the allowlisted Colab transfer from the two frozen Transformer files."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def build(*, roberta=False):
    from customer_support import transformer as ft

    ft.load_splits()
    config = ft.banking77_config()
    assert dict(enumerate(config["labels"])) == ft.label_config()["id2label"]
    files = [
        "requirements-transformer.txt",
        "notebooks/05_distilbert_finetuning.ipynb",
        *[
            "src/customer_support/" + name + ".py"
            for name in (
                "__init__",
                "data/__init__",
                "data/loader",
                "data/preparation",
                "data/splitting",
                "transformer",
                "finetune",
            )
        ],
        *[f"data/processed/banking77/transformer_{role}.parquet" for role in ft.SPLITS],
    ]
    if roberta:
        files[1] = "notebooks/11_roberta_training.ipynb"
        files.append("src/customer_support/roberta.py")
    payload = {name: (ROOT / name).read_bytes() for name in files}
    payload["configs/datasets.json"] = json.dumps(
        {
            "banking77": {
                k: config[k]
                for k in ("dataset_id", "revision", "labels", "license", "attribution")
            }
        },
        indent=2,
    ).encode()
    payload["manifest.json"] = json.dumps(
        {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()},
        sort_keys=True,
    ).encode()
    out = ROOT / (
        "artifacts/roberta/colab.zip" if roberta else "artifacts/colab/banking77.zip"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out, "w") as archive:
        for name, data in payload.items():
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    with ZipFile(out) as archive:
        assert set(archive.namelist()) == set(payload)
        assert all(archive.read(k) == v for k, v in payload.items())
    print(out.relative_to(ROOT), len(payload), "files", out.stat().st_size, "bytes")
    print(hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--roberta", action="store_true")
    build(roberta=parser.parse_args().roberta)
