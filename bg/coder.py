"""Compare native XML editing using the official Qwen2.5-Coder 3B Q4_K_M release."""

import json
import re
import time
from pathlib import Path

from llama_cpp import Llama
from lxml import etree as ET

from .sources import LOCK, MODELS, verify
from .svg import NS, changed, node, parse, render


def score(raw, row):
    before = Path(row["input"]).read_bytes()
    ref = Path(row["expected"]).read_bytes()
    candidate = parse(raw)
    score = {"text": [e.text for e in candidate.iter(NS + "text")]}
    if row["id"] == "edit-left":
        # Compare protected XML independently from the exact accepted palette.
        old = parse(before)
        for key in row["protected"]:
            if ET.tostring(node(old, key), method="c14n") != ET.tostring(
                node(candidate, key), method="c14n"
            ):
                raise ValueError("Protected ID changed: " + key)
        if old.get("viewBox") != candidate.get("viewBox"):
            raise ValueError("viewBox changed")
        a, b = [render(src, (1024, 512)) for src in (before, raw)]
        count, outside = changed(a, b, row["region"])
        score.update(changed=count, outside=outside)
        if not count or outside:
            raise ValueError("Incorrect visual region")
    # Ignore indentation, require the reference XML structure and exact colors.
    for tree in (candidate, expected := parse(ref)):
        for e in tree.iter():
            if e.text and not e.text.strip():
                e.text = None
            if e.tail and not e.tail.strip():
                e.tail = None
    score["exact_tree"] = ET.tostring(candidate, method="c14n") == ET.tostring(
        expected, method="c14n"
    )
    render(raw)
    return score


def main():
    start = time.monotonic()
    name = "coder-q4"
    verify(name)
    model_path = MODELS / name / next(iter(LOCK["hf"][name]["weights"]))
    llm = Llama(
        model_path=str(model_path),
        n_ctx=4096,
        n_threads=5,
        seed=42,
        verbose=False,
        chat_format="chatml",
    )
    print("Coder loaded", time.monotonic() - start, flush=True)
    for row in map(json.loads, Path("samples/heldout.jsonl").read_text().splitlines()):
        if row["id"] not in ("edit-case", "edit-left"):
            continue
        out = Path("work/coder") / row["id"]
        out.mkdir(exist_ok=False, parents=True)
        prompt = row["prompt"]
        if "colors" in row:
            prompt += " Copy the shared gradient as lens-left-paint. Use #dc8c20 and #ffe2a6 for its two stops."
        messages = [
            {
                "role": "system",
                "content": "Edit the supplied SVG. Return only the complete XML. Keep every other attribute and element intact.",
            },
            {"role": "user", "content": prompt + "\n" + Path(row["input"]).read_text()},
        ]
        t = time.monotonic()
        response = llm.create_chat_completion(messages, temperature=0, max_tokens=1536, seed=42)
        choice = response["choices"][0]
        raw = choice["message"]["content"].strip()
        info = dict(
            revision=LOCK["hf"][name]["revision"],
            seconds=time.monotonic() - t,
            usage=response["usage"],
            finish=choice["finish_reason"],
            seed=42,
            prompt=prompt,
        )
        (out / "raw.txt").write_text(raw)
        try:
            if info["finish"] == "length":
                raise ValueError("Truncated")
            raw = re.sub(r"^\x60{3}(?:xml|svg)?\s*|\s*\x60{3}$", "", raw)
            info.update(score(raw, row))
        except Exception as exc:
            info["error"] = f"{type(exc).__name__}: {exc}"
        (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
        print(row["id"], info, flush=True)


if __name__ == "__main__":
    main()
