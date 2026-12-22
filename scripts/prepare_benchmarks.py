"""Build the pinned RULER and LongBench inputs. Run from the repository root (needs network).

RULER examples come from the official scripts/data/prepare.py and its synthetic generators, run
unmodified in the pinned clone; only their inputs (essays, SQuAD, HF tokenizer) are fetched here.
At this commit the data scripts use their own manifest helpers, so no NeMo stub is needed.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

from tokenizers import Tokenizer

from static_direction_kv import benchmarks as b
from static_direction_kv.paths import QWEN
from static_direction_kv.runs import hash_file

RULER_COMMIT = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
LONGBENCH_COMMIT = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
TOKENIZER_REPO = "Qwen/Qwen3-4B-Base"
TOKENIZER_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
]
LONGBENCH_REPO = "zai-org/LongBench"
LONGBENCH_REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
LONGBENCH_ZIP_SHA = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"


def check_commit(repo, commit):
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != commit:
        raise SystemExit(f"{repo} is at {head}, expected {commit}")


def hf_tokenizer(model_dir, folder, repo, revision):
    """A folder AutoTokenizer can load, whose tokenizer.json is the evaluated model's."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        if (model_dir / name).exists():
            shutil.copy(model_dir / name, folder / name)
    if not (folder / "tokenizer_config.json").exists():
        from huggingface_hub import snapshot_download

        missing = [n for n in TOKENIZER_FILES if not (folder / n).exists()]
        snapshot_download(repo, revision=revision, allow_patterns=missing, local_dir=folder)
    if hash_file(folder / "tokenizer.json") != hash_file(model_dir / "tokenizer.json"):
        raise SystemExit(f"{folder} does not hold the tokenizer of {model_dir}")
    return folder


def fetch(url, target):
    if not target.exists():
        part = target.with_suffix(".part")
        with urlopen(url, timeout=120) as stream, part.open("wb") as out:
            shutil.copyfileobj(stream, out)
        part.replace(target)
    return target


def lfs_file(repo, relative):
    """RULER keeps *.json in git LFS; replace a pointer by the content its oid names."""
    path = repo / relative
    with path.open("rb") as f:
        head = f.read(200).decode("utf-8", "replace")
    if not head.startswith("version https://git-lfs"):
        return hash_file(path)
    oid = head.split("oid sha256:")[1].split()[0]
    url = f"https://media.githubusercontent.com/media/NVIDIA/RULER/{RULER_COMMIT}/{relative}"
    part = fetch(url, path.with_suffix(".lfs"))
    if hash_file(part) != oid:
        part.unlink()
        raise SystemExit(f"{url} does not match LFS oid {oid}")
    part.replace(path)
    return oid


def essays(json_dir, allow_missing):
    """Official downloader; it only prints failures, so they are checked here."""
    target = json_dir / "PaulGrahamEssays.json"
    log = json_dir / "essay_download.log"
    if not target.exists():
        done = subprocess.run(
            [sys.executable, "download_paulgraham_essay.py"],
            cwd=json_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        log.write_text(done.stdout + done.stderr)
    failed = log.read_text().count("Fail download") if log.exists() else None
    if failed and not allow_missing:
        target.unlink(missing_ok=True)
        raise SystemExit(f"{failed} essays failed to download, see {log}")
    return {"essays_sha256": hash_file(target), "essays_failed": failed}


def punkt():
    """prepare.py only checks `punkt`; current nltk also needs `punkt_tab`."""
    import nltk

    for name in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{name}")
        except LookupError:
            if not nltk.download(name):
                raise SystemExit(f"could not download nltk {name}")


def generate_ruler(data_scripts, work, task, tokenizer_dir, n):
    """Call official prepare.py; it swallows generator errors, so the output is verified."""
    output = work / task / "validation.jsonl"
    output.unlink(missing_ok=True)
    command = [
        sys.executable,
        "prepare.py",
        *("--save_dir", str(work), "--benchmark", "synthetic", "--task", task),
        *("--tokenizer_path", str(tokenizer_dir), "--tokenizer_type", "hf"),
        *("--max_seq_length", str(b.CONTEXT), "--model_template_type", "base"),
        *("--num_samples", str(n), "--random_seed", str(b.RULER_SEED)),
    ]
    # The generators are launched as `python`, which must be this interpreter.
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    subprocess.run(command, cwd=data_scripts, env=env, check=True)
    rows = b.read_jsonl(output) if output.exists() else []
    if len(rows) != n:
        raise SystemExit(f"{task}: official generator wrote {len(rows)} of {n} examples")
    return rows


def ruler(args):
    repo = args.ruler_dir.expanduser().resolve()
    check_commit(repo, RULER_COMMIT)
    data_scripts = repo / "scripts/data"
    json_dir = data_scripts / "synthetic/json"
    out = args.out.resolve()
    tok_dir = hf_tokenizer(
        args.model_dir,
        (args.tokenizer_dir or out.parent / f"{args.model_dir.name}_hf_tokenizer").resolve(),
        args.tokenizer_repo,
        args.tokenizer_revision,
    )
    work = out / "ruler_official"
    for path in (repo, work, tok_dir):
        assert " " not in str(path), f"official prepare.py cannot take spaces: {path}"
    work.mkdir(parents=True, exist_ok=True)
    punkt()
    sources = essays(json_dir, args.allow_missing_essays)
    if "cwe" in args.tasks:
        words = "scripts/data/synthetic/json/english_words.json"
        sources["english_words_sha256"] = lfs_file(repo, words)
    if "qa_1" in args.tasks:
        sources["squad_sha256"] = hash_file(fetch(SQUAD_URL, json_dir / "squad.json"))
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    for task in args.tasks:
        rows = generate_ruler(data_scripts, work, task, tok_dir, args.num_samples)
        for row in rows:
            ids = tokenizer.encode(b.prompt_text(row), add_special_tokens=False).ids
            row["n_tokens"] = len(ids)  # the runner adds BOS for Llama/Mistral
        longest = max(row["n_tokens"] + b.RULER_MAX_NEW[task] for row in rows)
        # The runner's BOS for Llama/Mistral is not counted by the official script.
        if longest > b.CONTEXT:
            raise SystemExit(f"{task}: prompt plus generation is {longest} tokens")
        meta = dict(
            sources,
            commit=RULER_COMMIT,
            seed=b.RULER_SEED,
            max_seq_length=b.CONTEXT,
            template="base",
            tokens_to_generate=b.RULER_MAX_NEW[task],
            tokenizer_sha256=hash_file(args.model_dir / "tokenizer.json"),
            max_prompt_plus_new=longest,
        )
        b.write_task(out / "ruler", task, rows, meta)
        print(f"ruler {task}: {len(rows)} examples, longest {longest} tokens")


def longbench_rows(source, template, tokenizer, max_len, order):
    rows = []
    for index in order:
        item = source[index]
        prompt, truncated = b.truncate_middle(template.format(**item), tokenizer, max_len)
        rows.append(
            {
                "index": index,
                "id": item.get("_id"),
                "input": prompt,
                "outputs": item["answers"],
                "length": len(tokenizer.encode(prompt).ids),
                "truncated": truncated,
            }
        )
    return rows


def longbench(args):
    repo = args.longbench_dir.expanduser().resolve()
    check_commit(repo, LONGBENCH_COMMIT)
    config = repo / "LongBench/config"
    templates = json.loads((config / "dataset2prompt.json").read_text(encoding="utf-8"))
    limits = json.loads((config / "dataset2maxlen.json").read_text())
    out = args.out.resolve()
    archive = args.longbench_zip
    if archive is None:
        from huggingface_hub import hf_hub_download

        archive = hf_hub_download(
            LONGBENCH_REPO,
            "data.zip",
            repo_type="dataset",
            revision=LONGBENCH_REVISION,
            local_dir=out / "longbench_source",
        )
    zip_sha = hash_file(Path(archive))
    if zip_sha != LONGBENCH_ZIP_SHA:
        print(f"WARNING: data.zip sha256 {zip_sha} differs from recorded {LONGBENCH_ZIP_SHA}")
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    for task, max_new in b.LONGBENCH_MAX_NEW.items():
        assert limits[task] == max_new, f"{task}: official max generation changed"
        with zipfile.ZipFile(archive) as z:
            lines = z.read(f"data/{task}.jsonl").decode("utf-8").split("\n")
        source = [json.loads(line) for line in lines if line.strip()]
        order = b.fixed_order(len(source))[: args.longbench_samples]
        rows = longbench_rows(source, templates[task], tokenizer, b.CONTEXT - max_new, order)
        meta = dict(
            commit=LONGBENCH_COMMIT,
            repo=LONGBENCH_REPO,
            revision=LONGBENCH_REVISION,
            zip_sha256=zip_sha,
            order_seed=b.SEED,
            source_examples=len(source),
            max_new=max_new,
            max_prompt=b.CONTEXT - max_new,
            truncated=sum(r["truncated"] for r in rows),
            tokenizer_sha256=hash_file(args.model_dir / "tokenizer.json"),
        )
        b.write_task(out / "longbench", task, rows, meta)
        print(f"longbench {task}: {len(rows)} examples, {meta['truncated']} truncated")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=("ruler", "longbench", "all"))
    p.add_argument("--ruler-dir", type=Path, default=Path("~/work/RULER"))
    p.add_argument("--longbench-dir", type=Path, default=Path("~/work/LongBench"))
    p.add_argument("--model-dir", type=Path, default=QWEN)
    p.add_argument("--out", type=Path, default=b.DATA)
    p.add_argument("--tokenizer-dir", type=Path, help="default <out>/../<model>_hf_tokenizer")
    p.add_argument("--tokenizer-repo", default=TOKENIZER_REPO)
    p.add_argument("--tokenizer-revision", default=TOKENIZER_REVISION)
    p.add_argument("--tasks", nargs="+", choices=list(b.RULER_MAX_NEW), help="RULER tasks")
    p.add_argument("--num-samples", type=int, default=100, help="RULER examples per task")
    p.add_argument("--longbench-samples", type=int, help="default: all")
    p.add_argument("--longbench-zip", type=Path, help="use a local data.zip")
    p.add_argument("--allow-missing-essays", action="store_true")
    args = p.parse_args(argv)
    args.tasks = args.tasks or list(b.RULER_MAX_NEW)
    if args.what in ("ruler", "all"):
        ruler(args)
    if args.what in ("longbench", "all"):
        longbench(args)


if __name__ == "__main__":
    main()
