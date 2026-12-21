"""Run records: atomic writes, frozen descriptors and content hashes."""

import csv
import hashlib
import io
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_hashes(study):
    """Hash the shared package and one study folder, so a resumed run detects any code change."""
    files = {
        f"static_direction_kv/{p.relative_to(PACKAGE).as_posix()}": p for p in PACKAGE.rglob("*")
    }
    files |= {f"{study.name}/{p.name}": p for p in study.iterdir()}
    return {k: hash_file(p) for k, p in sorted(files.items()) if p.suffix in (".py", ".json")}


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def freeze(path, value):
    blob = json.dumps(value, sort_keys=True, indent=2) + "\n"
    if path.exists() and path.read_text() != blob:
        raise ValueError(f"{path} differs from the resumed run. Use a fresh output path.")
    if not path.exists():
        atomic(path, blob)


def write_csv(path, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, buf.getvalue())
