"""Fetch the pinned public input artifacts into the current research directory."""

import argparse
import hashlib
import json
import shutil
from urllib.request import urlopen

from huggingface_hub import snapshot_download

from static_direction_kv.paths import INPUTS, RESOURCES

VERSIONS = json.loads((RESOURCES / "protocol.json").read_text())["archives"]
CPYTHON_SHA = "d2c5dbd73111a80ee654489eb0f52b663b38ef9ce9e9323312515d941d0dfaa2"


def model(key, repository):
    return snapshot_download(
        repository,
        revision=VERSIONS[key],
        token=False,
        allow_patterns=[
            "model.safetensors",
            "model-*.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json",
            "config.json",
        ],
        local_dir=INPUTS / key,
    )


def wiki(language):
    return snapshot_download(
        "Salesforce/wikitext",
        repo_type="dataset",
        revision=VERSIONS["wikitext"],
        token=False,
        allow_patterns=[
            (
                "wikitext-103-raw-v1/*.parquet"
                if language
                else "wikitext-103-raw-v1/validation*.parquet"
            )
        ],
        local_dir=INPUTS / "wiki",
    )


def cpython():
    target = INPUTS / f"cpython-{VERSIONS['cpython']}.tar.gz"
    temp = target.with_suffix(".part")
    if not target.exists():
        url = f"https://codeload.github.com/python/cpython/tar.gz/refs/tags/{VERSIONS['cpython']}"
        with urlopen(url, timeout=90) as stream, temp.open("wb") as out:
            shutil.copyfileobj(stream, out)
        with temp.open("rb") as staged:
            assert hashlib.file_digest(staged, "sha256").hexdigest() == CPYTHON_SHA
        temp.replace(target)
    with target.open("rb") as existing:
        assert hashlib.file_digest(existing, "sha256").hexdigest() == CPYTHON_SHA
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    INPUTS.mkdir(exist_ok=True)
    print(model("qwen3", "Qwen/Qwen3-4B-Base"))
    print(wiki(args.language))
    if not args.smoke:
        print(cpython())
