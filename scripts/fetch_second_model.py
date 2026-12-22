"""Download the second model family: Llama-3.1-8B if accessible, else Mistral-7B-v0.3.

Uses the machine's existing Hugging Face login and never asks for or prints a token. The choice
is recorded once in choice.json and kept on later runs. Only an access refusal selects Mistral;
a network or disk error aborts so that the command can be repeated.
"""

import json

from huggingface_hub import auth_check, snapshot_download
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

from static_direction_kv.paths import INPUTS
from static_direction_kv.runs import atomic

TARGET = INPUTS / "second_model"
LLAMA = ("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b")
MISTRAL = ("mistralai/Mistral-7B-v0.3", "caa1feb0e54d415e2df31207e5f4e273e33509b1")
FILES = [
    "model-*.safetensors",
    "model.safetensors",
    "model.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
]


def refused(error):
    """Whether the error means this machine may not read the repository."""
    if isinstance(error, LocalTokenNotFoundError):
        return True
    response = getattr(error, "response", None)
    return getattr(response, "status_code", None) in (401, 403, 404)


def download(repo, revision):
    snapshot_download(repo, revision=revision, allow_patterns=FILES, local_dir=TARGET)


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    record = TARGET / "choice.json"
    if record.exists():
        choice = json.loads(record.read_text())
        download(choice["model"], choice["revision"])
    else:
        reason = "Llama download succeeded"
        repo, revision = LLAMA
        try:
            auth_check(repo)
            download(repo, revision)
        except (HfHubHTTPError, LocalTokenNotFoundError) as error:
            if not refused(error):
                raise
            reason = f"no access to {repo} ({type(error).__name__})"
            repo, revision = MISTRAL
            download(repo, revision)
        choice = dict(model=repo, revision=revision, reason=reason)
        atomic(record, json.dumps(choice, indent=2) + "\n")
    print(json.dumps(choice))


if __name__ == "__main__":
    main()
