"""Pinned external checkouts and model artifacts. Never download generic Qwen weights."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.getenv("BLUEGOLD_HOME", ROOT)).resolve()
MODELS = HOME / "models"
UPSTREAM = HOME / "upstream"
LOCK = json.loads((ROOT / "sources.json").read_text())


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkout(name, fetch=False):
    repo, rev = next((k, v) for k, v in LOCK["git"].items() if k.split("/")[1] == name)
    dest = UPSTREAM / name
    if fetch and not dest.exists():
        dest.mkdir(parents=True)
        for args in (
            ["init"],
            ["fetch", "--depth=1", f"https://github.com/{repo}.git", rev],
            ["checkout", "--detach", rev],
        ):
            subprocess.run(["git", *args], cwd=dest, check=True)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip() != rev:
        raise ValueError(f"Unexpected {name} revision")
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "*.py", "*.yaml"], cwd=dest, check=True
    )
    return dest


def verify(name):
    for filename, expected in LOCK["hf"][name]["weights"].items():
        if digest(MODELS / name / filename) != expected:
            raise ValueError(f"Checksum mismatch for {name}/{filename}")


def download(name):
    info = LOCK["hf"][name]
    base = MODELS / name
    base.mkdir(parents=True, exist_ok=True)
    for filename in [*info["files"], *info["weights"]]:
        path = base / filename
        if path.exists():
            continue
        url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/{filename}"
        tmp = base / (filename + ".part")
        print("Fetching", name, filename, flush=True)
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", tmp, url], check=True)
        if filename in info["weights"] and digest(tmp) != info["weights"][filename]:
            raise ValueError(f"Checksum mismatch for {filename}")
        tmp.replace(path)
    verify(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("components", nargs="+", choices=["code", *LOCK["hf"]])
    for tag in parser.parse_args().components:
        if tag == "code":
            for slug in LOCK["git"]:
                checkout(slug.split("/")[1], True)
        else:
            download(tag)
